"""Offline woven codec rate/distortion probe. No playback, sockets or video export."""
import argparse
import csv
import ctypes as ct
from ctypes.util import find_library
from pathlib import Path
import time

from temporal_probe import (DEFAULT_CALIBRATION, DEFAULT_CHECKPOINT, StreamPipeline, cv2,
                            decode, encode_jpeg_420, np, render_views_from_disparity,
                            shape_stream_disparity, small_layers, weave_uniforms)
from go_realtime_streaming.video import extract_window
from numba import njit

# Match the representative no-flip calibration in temporal_probe.py.
PITCH, TILT = 234., -.268
BLOCK = 32


def phase_vectors():
    """Rank nearby translations by phase error in views plus spatial distance."""
    ranked = []
    for y in range(1, 9):
        for x in range(1, 19):
            phase = PITCH * (x / 1440 - y * TILT / 2560)
            score = abs(phase - round(phase)) * 66 + np.hypot(x, y) / 10
            ranked.append((score, x, y))
    return [(x, y) for _, x, y in sorted(ranked)[:4]]


@njit
def blocks(a, prev, vectors, spatial_count):
    # Quantize first. All predictors reference reconstructed symbols. No
    # dependency on unquantized source pixels at decode. Block mode zero
    # means exact reuse; the last mode codes levels against black.
    h, w, _ = a.shape
    modes = np.zeros((h // BLOCK, w // BLOCK), np.uint8)
    output = np.empty(a.size, np.uint8)
    pos = 0
    rice_bits = 0
    for by in range(0, h, BLOCK):
        for bx in range(0, w, BLOCK):
            best = 1e20
            mode = len(vectors)
            # Compare a regular sample grid, then code every sample exactly.
            for k in range(len(vectors) + 1):
                if prev.size == 0 and spatial_count <= k < len(vectors):
                    continue
                dx, dy = (vectors[k,0],vectors[k,1]) if k < len(vectors) else (0, 0)
                cost = 0
                for y in range(by + 1, by + BLOCK, 4):
                    for x in range(bx + 1, bx + BLOCK, 4):
                        for ch in range(3):
                            pred = 0
                            if 0 <= y-dy < h and 0 <= x-dx < w:
                                if k < spatial_count:
                                    pred = a[y-dy, x-dx, ch]
                                elif k < len(vectors):
                                    pred = prev[y-dy, x-dx, ch]
                            cost += abs(np.int32(a[y,x,ch]) - np.int32(pred))
                if cost < best:
                    best, mode = cost, k
            start = pos
            dx, dy = (vectors[mode,0],vectors[mode,1]) if mode < len(vectors) else (0, 0)
            nonzero = 0
            for y in range(by, by + BLOCK):
                for x in range(bx, bx + BLOCK):
                    for ch in range(3):
                        pred = 0
                        if 0 <= y-dy < h and 0 <= x-dx < w:
                            if mode < spatial_count:
                                pred = a[y-dy, x-dx, ch]
                            elif mode < len(vectors):
                                pred = prev[y-dy, x-dx, ch]
                        d = np.int32(a[y,x,ch]) - np.int32(pred)
                        z = 2*d if d >= 0 else -2*d-1
                        nonzero |= z
                        output[pos] = z
                        pos += 1
            if nonzero == 0 and mode == spatial_count and mode < len(vectors):
                pos = start
                continue
            modes[by//BLOCK, bx//BLOCK] = mode + 1
            # Exact Rice bit count, 3 bits per non-skip block for k.
            bits = 1 << 30
            for k in range(6):
                n = (pos-start)*(k+1)
                for i in range(start, pos):
                    n += output[i] >> k
                bits = min(bits, n)
            rice_bits += 3 + bits
    return output[:pos], modes, (rice_bits + 7)//8


@njit
def unpack(shape, prev, vectors, spatial_count, data, modes):
    result = np.zeros(shape, np.uint8)
    h, w, _ = shape
    pos = 0
    for by in range(0,h,BLOCK):
        for bx in range(0,w,BLOCK):
            mode = int(modes[by//BLOCK,bx//BLOCK]) - 1
            dx, dy = (vectors[mode,0],vectors[mode,1]) if 0 <= mode < len(vectors) else (0,0)
            for y in range(by,by+BLOCK):
                for x in range(bx,bx+BLOCK):
                    for ch in range(3):
                        if mode == -1:
                            result[y,x,ch] = prev[y,x,ch]
                            continue
                        pred = 0
                        if 0 <= y-dy < h and 0 <= x-dx < w:
                            if mode < spatial_count:
                                pred = result[y-dy,x-dx,ch]
                            elif mode < len(vectors):
                                pred = prev[y-dy,x-dx,ch]
                        z = np.int32(data[pos])
                        result[y,x,ch] = pred + ((z >> 1) ^ -(z & 1))
                        pos += 1
    assert pos == len(data)
    return result


@njit
def rans_bytes(data):
    # Byte-renormalized rANS, 12-bit static frequencies. Count emitted bytes
    # directly, including uint32 state and a dense 16-bit frequency table.
    if not len(data):
        return 0
    counts = np.zeros(256, np.int64)
    for b in data:
        counts[b] += 1
    used = np.count_nonzero(counts)
    freq = counts * (4096-used) // len(data) + (counts > 0)
    freq[np.argmax(freq)] += 4096 - freq.sum()
    start = np.cumsum(freq) - freq
    state = 1 << 23
    n = 516
    for i in range(len(data)-1,-1,-1):
        b = data[i]
        f = freq[b]
        while state >= (1 << 19)*f:
            n += 1
            state >>= 8
        state = (state//f)*4096 + state%f + start[b]
    return n


def zstd_counter(path):
    lib = ct.CDLL(path or find_library("zstd") or "libzstd.dll")
    compress = lib.ZSTD_compress
    compress.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
    compress.restype = ct.c_size_t
    buf = ct.create_string_buffer(12_000_000)

    def size(data):
        n = compress(buf, len(buf), data.ctypes.data, data.size, 1)
        if n > len(buf):
            raise RuntimeError("Zstandard compression failed")
        return n
    return size


@njit
def angular_error(x, recon, ids):
    # RMSE of errors in adjacent angular-bin differences in 16x16 panel cells.
    # Binning is independent per physical channel. No missing rays are invented.
    sums = np.empty(8, np.int32)
    counts = np.empty(8, np.int32)
    total, n = 0., 0
    for y in range(0,2560,16):
        for x0 in range(0,1440,16):
            for ch in range(3):
                sums[:] = 0
                counts[:] = 0
                for j in range(y,y+16):
                    for i in range(x0,x0+16):
                        k = ids[j,i,ch]*8//66
                        sums[k] += np.int32(x[j,i,ch])-np.int32(recon[j,i,ch])
                        counts[k] += 1
                for k in range(7):
                    if counts[k] and counts[k+1]:
                        total += (sums[k]/counts[k] - sums[k+1]/counts[k+1])**2
                        n += 1
    return np.sqrt(total/n)

def experiment(args):
    zstd = zstd_counter(args.zstd)
    u = weave_uniforms(DEFAULT_CALIBRATION)
    u.update(pitch=PITCH, tilt=TILT, center=.3076)
    pipe = StreamPipeline(DEFAULT_CHECKPOINT, u)
    # Weave view IDs with the exact same shader and output orientation.
    labels = np.broadcast_to(np.arange(66,dtype=np.uint8)[:,None,None,None], (66,256,140,3))
    ids = pipe.weaver.weave_layers(labels)
    assert ids.max() == 65
    aligned = phase_vectors()
    print("Aligned", aligned, flush=True)
    spatial = [(1,0),(0,1)] + aligned
    motion = [(0,0)] + aligned + [(-x,-y) for x,y in aligned]
    try:
        with open(args.csv, "w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow("scene frame method levels bytes rice rans zstd psnr angular skip temporal motion spatial raw".split())
            for name, file, start in args.clip:
                cap = cv2.VideoCapture(file)
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
                fps = cap.get(cv2.CAP_PROP_FPS)
                prev = {}
                last = -1
                for i in range(args.frames):
                    t = time.perf_counter()
                    index = round(i*fps/24)
                    while last < index:
                        if not cap.grab():
                            raise RuntimeError(file)
                        last += 1
                    rgb = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
                    crop = extract_window(rgb)
                    d = shape_stream_disparity(pipe.depth_fn(crop),depth=200)
                    image = pipe.weaver.weave_layers(small_layers(render_views_from_disparity(crop,d)))
                    for quality in (35,60,85):
                        buf = encode_jpeg_420(image,quality)
                        rec = decode(buf)
                        writer.writerow([name,i,"jpeg",quality,len(buf),"","","",cv2.PSNR(image,rec),angular_error(image,rec,ids)])
                    for steps in (5,8,12):
                        # Uniform levels including both endpoints. All modes
                        # reconstruct the same symbols for direct rate comparison.
                        q = cv2.LUT(image,np.rint(np.arange(256)*steps/255).astype(np.uint8))
                        rec = cv2.LUT(q,np.clip(np.rint(np.arange(256)*255/steps),0,255).astype(np.uint8))
                        quality = [cv2.PSNR(image,rec),angular_error(image,rec,ids)]
                        for method, choices in (("neighbors",spatial[:2]),("phase",spatial),("hybrid",spatial+motion)):
                            if method != "hybrid" and i >= args.intra:
                                continue
                            count = min(len(spatial),len(choices))
                            vectors = np.array(choices,np.int32)
                            ref = prev.get(steps) if method == "hybrid" else None
                            if ref is None:
                                ref = np.empty((0,0,3),np.uint8)
                            data, modes, rice = blocks(q,ref,vectors,count)
                            if i < 2:
                                check = unpack(q.shape,ref,vectors,count,data,modes)
                                assert np.array_equal(q,check), (name,i,method)
                            rates = [modes.size+n for n in (rice,rans_bytes(data),zstd(data))]
                            counts = np.bincount(modes.ravel(),minlength=len(spatial+motion)+2)
                            parts = [counts[0],counts[count+1] if method=="hybrid" else 0,
                                     counts[count+2:len(choices)+1].sum(),counts[1:count+1].sum(),counts[len(choices)+1]]
                            assert sum(parts) == modes.size
                            writer.writerow([name,i,method,steps+1,min(rates),*rates,*quality,*parts])
                        prev[steps] = q
                    pipe.release_woven(image)
                    out.flush()
                    print(name,i,round(time.perf_counter()-t,2),flush=True)
                cap.release()
    finally:
        pipe.release_woven(ids)
        pipe.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="append", nargs=3, required=True, metavar=("LABEL","PATH","START_FRAME"))
    parser.add_argument("--frames",type=int,default=12)
    parser.add_argument("--intra",type=int,default=3,help="Frames per clip with additional spatial-only comparisons")
    parser.add_argument("--zstd",help="Path to libzstd")
    parser.add_argument("--csv",default="spatial-probe.csv")
    experiment(parser.parse_args())

