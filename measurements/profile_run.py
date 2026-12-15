"""Offline rate-control exercise, host times only. No network or audio."""
import argparse
import csv
import time
from aligned_budget import (DEFAULT_CALIBRATION, DEFAULT_CHECKPOINT, Decoder, StreamPipeline,
                            cv2, extract_window, np, render_views_from_disparity,
                            shape_stream_disparity, small_layers, weave_uniforms)
from go_realtime_streaming.lenticular import alignment_rows, encode
from go_realtime_streaming.quality import QualityController
from numba import njit


@njit
def errors(x, y, ids, previous, has_previous, step=16):
    """Measure 16x16 cells. step=64 samples one cell out of each 4x4 grid."""
    a = np.empty(8, np.int32)
    n = np.empty(8, np.int32)
    mse = angular = flicker = 0.
    rays = samples = 0
    for row in range(0, x.shape[0]-15, step):
        for col in range(0, x.shape[1]-15, step):
            for c in range(3):
                a[:] = 0
                n[:] = 0
                for j in range(row,row+16):
                    for k in range(col,col+16):
                        b = ids[j,k,c]*8//66
                        diff = np.int32(x[j,k,c])-np.int32(y[j,k,c])
                        a[b] += diff
                        n[b] += 1
                        mse += diff*diff
                        if has_previous:
                            flicker += (diff-previous[j,k,c])**2
                        previous[j,k,c] = diff
                        samples += 1
                for b in range(7):
                    if n[b] and n[b+1]:
                        angular += (a[b]/n[b]-a[b+1]/n[b+1])**2
                        rays += 1
    return 10*np.log10(65025/max(mse/samples,1e-9)), np.sqrt(angular/max(1,rays)), np.sqrt(flicker/samples)


def frames(path, start, length):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    fps = cap.get(cv2.CAP_PROP_FPS)
    last = -1
    try:
        for i in range(length):
            while last < round(i*fps/24):
                if not cap.grab():
                    raise RuntimeError((path,start,i))
                last += 1
            yield extract_window(cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def run(args):
    library = Decoder(args.turbojpeg)
    with open(args.csv,"w",newline="") as out:
        writer = csv.writer(out)
        writer.writerow("camera scene depth frame budget q bytes encode_ms decode_ms psnr angular flicker".split())
        for camera,(pitch,tilt) in enumerate([(234.,-.268),(217.,.32)]):
            if args.continuous and camera:
                break
            u = weave_uniforms(DEFAULT_CALIBRATION)
            u.update(pitch=pitch,tilt=tilt,center=.3076)
            pipe = StreamPipeline(DEFAULT_CHECKPOINT,u)
            w = pipe.weaver
            offsets = alignment_rows(w)
            ids = w.weave_layers(np.broadcast_to(np.arange(66,dtype=np.uint8)[:,None,None,None],(66,2,2,3)))
            prev = np.empty(ids.shape,np.int16)
            print("camera",camera,offsets,flush=True)
            for scene,path in enumerate(args.clips):
                for k,depth in enumerate([50,100,150,200,300] if not args.continuous else [200]):
                    budget = [75000,100000,125000,150000,175000,200000][(camera*15+scene*5+k)%6]
                    if args.continuous:
                        budget = 175000
                    controller = QualityController(1,100,budget*24*8/1e6)
                    start = 0 if args.continuous else k*155
                    for i,c in enumerate(frames(path,start,1440 if args.continuous else 100)):
                        d = shape_stream_disparity(pipe.depth_fn(c),depth=min(200,depth))
                        if depth > 200:
                            d *= depth/200  # Extrapolated research case only.
                        x = w.weave_layers(small_layers(render_views_from_disparity(c,d)))
                        q = controller.current()
                        t = time.perf_counter()
                        blob = encode(x,q,offsets,True)
                        mid = time.perf_counter()
                        decoded = library.decode(blob)
                        end = time.perf_counter()
                        controller.after_encode(len(blob))
                        for ch,dy in ((0,offsets[0]),(2,offsets[1])):
                            decoded[:,:,ch] = np.roll(decoded[:,:,ch],-dy,axis=0)
                        metrics = errors(x,decoded,ids,prev,i>0,64)
                        writer.writerow([camera,scene,depth,i,budget,q,len(blob),(mid-t)*1000,(end-mid)*1000,*metrics])
                        w.release(x)
                    out.flush()
                    print(camera,scene,depth,budget,flush=True)
            w.release(ids)
            pipe.close()
    library.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips",nargs="+",required=True)
    p.add_argument("--turbojpeg",required=True)
    p.add_argument("--csv",required=True)
    p.add_argument("--continuous",action="store_true")
    run(p.parse_args())

