"""Matched byte ceiling experiment. Use the same TurboJPEG flags as the Go."""
import ctypes as ct

from woven_jpeg_probe import (PITCH, TILT, DEFAULT_CALIBRATION, DEFAULT_CHECKPOINT, StreamPipeline,
                              angular_error, argparse, csv, cv2, encode_jpeg_420, extract_window,
                              np, render_views_from_disparity, shape_stream_disparity, small_layers,
                              weave_uniforms, align)


class Decoder:
    def __init__(self, path):
        self.lib = ct.CDLL(path)
        self.lib.tjInitDecompress.restype = ct.c_void_p
        self.lib.tjDecompress2.argtypes = [ct.c_void_p,ct.c_char_p,ct.c_ulong,ct.c_void_p]+[ct.c_int]*5
        self.lib.tjDestroy.argtypes = [ct.c_void_p]
        self.handle = self.lib.tjInitDecompress()
        if not self.handle:
            raise RuntimeError("Cannot create TurboJPEG decoder")
        self.bgrx = np.empty((2560,1440,4),np.uint8)

    def decode(self, blob):
        # TJPF_BGRX = 3, TJFLAG_FASTUPSAMPLE = 256, TJFLAG_FASTDCT = 2048.
        if self.lib.tjDecompress2(self.handle,blob,len(blob),self.bgrx.ctypes.data,
                                  1440,0,2560,3,256|2048):
            raise RuntimeError("JPEG decoding failed")
        return self.bgrx[:,:,:3].copy()

    def close(self):
        self.lib.tjDestroy(self.handle)


def fit(image, budget):
    # Offline rate search only. Not intended for the live sender.
    low, high = 1, 100
    best = None
    while low <= high:
        q = (low + high)//2
        blob = encode_jpeg_420(image,q)
        if len(blob) <= budget:
            best = q, blob
            low = q+1
        else:
            high = q-1
    if best is None:
        raise ValueError("Budget too small")
    return best


def run(args):
    decoder = Decoder(args.turbojpeg)
    u = weave_uniforms(DEFAULT_CALIBRATION)
    u.update(pitch=PITCH,tilt=TILT,center=.3076)
    pipe = StreamPipeline(DEFAULT_CHECKPOINT,u)
    ids = pipe.weaver.weave_layers(np.broadcast_to(np.arange(66,dtype=np.uint8)[:,None,None,None],(66,256,140,3)))
    try:
        with open(args.csv,"w",newline="") as out:
            writer = csv.writer(out)
            writer.writerow("scene frame shift quality bytes psnr angular".split())
            for scene,file,start in args.clip:
                cap = cv2.VideoCapture(file)
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(start))
                fps = cap.get(cv2.CAP_PROP_FPS)
                last = -1
                for i in range(args.frames):
                    while last < round(i*fps/24):
                        if not cap.grab():
                            raise RuntimeError(file)
                        last += 1
                    c = extract_window(cv2.cvtColor(cap.retrieve()[1],cv2.COLOR_BGR2RGB))
                    disparity = shape_stream_disparity(pipe.depth_fn(c),depth=200)
                    x = pipe.weaver.weave_layers(small_layers(render_views_from_disparity(c,disparity)))
                    for shift in [0,2]:
                        src = align(x,shift) if shift else x
                        if shift and i == 0:
                            assert np.array_equal(x,align(src,-shift))
                        q,blob = fit(src,args.budget)
                        y = decoder.decode(blob)
                        if shift:
                            y = align(y,-shift)
                        writer.writerow([scene,i,shift,q,len(blob),cv2.PSNR(x,y),angular_error(x,y,ids)])
                    pipe.release_woven(x)
                cap.release()
                print(scene,flush=True)
    finally:
        pipe.release_woven(ids)
        pipe.close()
        decoder.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="append", nargs=3, required=True)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--budget", type=int, default=200000)
    parser.add_argument("--turbojpeg", required=True)
    parser.add_argument("--csv",default="aligned-budget.csv")
    run(parser.parse_args())

