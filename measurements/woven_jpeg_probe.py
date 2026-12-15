"""Additional full-panel JPEG predictors on the same input windows as spatial_probe."""
from spatial_probe import (PITCH, TILT, DEFAULT_CALIBRATION, DEFAULT_CHECKPOINT, StreamPipeline,
                           angular_error, argparse, csv, cv2, decode, encode_jpeg_420, extract_window,
                           np, render_views_from_disparity, shape_stream_disparity, small_layers, weave_uniforms)


def tiles(image):
    return image.reshape(80,32,45,32,3).transpose(0,2,1,3,4).reshape(3600,32,32,3)


def tile_update(x, state, full, base):
    src = tiles(x)
    if state is not None:
        old, decoded = state
        diff = cv2.absdiff(src.reshape(-1,32,3),old.reshape(-1,32,3)).reshape(3600,-1)
        mask = (diff.mean(1)>2) | (diff.max(1)>48)
        n = int(mask.sum())
        if n == 0:
            return 450, state, 0
        atlas = np.zeros(((n+44)//45*45,32,32,3),np.uint8)
        atlas[:n] = src[mask]
        packed = atlas.reshape(-1,45,32,32,3).transpose(0,2,1,3,4).reshape(-1,1440,3)
        delta = encode_jpeg_420(packed,60)
        if len(delta)+450 < full:
            old[mask] = src[mask]
            decoded[mask] = decode(delta).reshape(-1,32,45,32,3).transpose(0,2,1,3,4).reshape(-1,32,32,3)[:n]
            return len(delta)+450, state, n
    return full, (src.copy(),tiles(base).copy()), 3600


def align(image, shift):
    b,g,r = cv2.split(image)
    return cv2.merge((np.roll(b,shift,axis=0),g,np.roll(r,-shift,axis=0)))


def run(args):
    u = weave_uniforms(DEFAULT_CALIBRATION)
    u.update(pitch=PITCH,tilt=TILT,center=.3076)
    pipe = StreamPipeline(DEFAULT_CHECKPOINT,u)
    ids = pipe.weaver.weave_layers(np.broadcast_to(np.arange(66,dtype=np.uint8)[:,None,None,None],(66,256,140,3)))
    with open(args.csv,"w",newline="") as out:
        writer = csv.writer(out)
        writer.writerow("scene frame method quality bytes psnr angular tiles".split())
        for scene,file,start in args.clip:
            cap = cv2.VideoCapture(file)
            cap.set(1,int(start))
            fps = cap.get(5)
            last = -1
            state, refs = {}, {}
            for i in range(args.frames):
                while last < round(i*fps/24):
                    assert cap.grab()
                    last += 1
                c = extract_window(cv2.cvtColor(cap.retrieve()[1],cv2.COLOR_BGR2RGB))
                d = shape_stream_disparity(pipe.depth_fn(c),depth=200)
                stable = d.copy()
                if i:
                    lock = (cv2.absdiff(c,old).max(2)<=2) & (np.abs(d-prev)<.20)
                    stable[lock] = prev[lock]
                prev, old = stable, c
                for tag, disparity in (("",d),("_stable",stable)):
                    x = pipe.weaver.weave_layers(small_layers(render_views_from_disparity(c,disparity)))
                    if not tag:
                        original = x.copy()
                    def log(method,q,n,rec,count=""):
                        writer.writerow([scene,i,method+tag,q,n,cv2.PSNR(original,rec),angular_error(original,rec,ids),count])
                    base = encode_jpeg_420(x,60)
                    full = decode(base)
                    log("jpeg",60,len(base),full)
                    size,state[tag],n = tile_update(x,state.get(tag),len(base),full)
                    tiled = state[tag][1].reshape(80,45,32,32,3).transpose(0,2,1,3,4).reshape(2560,1440,3)
                    log("tiles",60,size,tiled,n)
                    size,rec = len(base),full
                    if i:
                        err = encode_jpeg_420(cv2.addWeighted(x,1,refs[tag],-1,128),60)
                        if len(err)<size:
                            size,rec = len(err),cv2.addWeighted(refs[tag],1,decode(err),1,-128)
                    refs[tag] = rec
                    log("residual",60,size,rec)
                    if not tag:
                        # With these subpixel offsets the channel separation is ~2.21 scanlines.
                        shifted = align(x,2)
                        for q in (25,35,45,60):
                            blob = encode_jpeg_420(shifted,q)
                            log("aligned",q,len(blob),align(decode(blob),-2))
                    pipe.release_woven(x)
            cap.release()
            print(scene,flush=True)
    pipe.release_woven(ids)
    pipe.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="append", nargs=3, required=True)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--csv",default="woven-jpeg.csv")
    run(parser.parse_args())

