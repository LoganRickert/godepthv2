"""Offline rate/distortion sweep for woven JPEG. Run --tune first, then evaluate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
import json
from pathlib import Path
from threading import local

from aligned_budget import (Decoder, DEFAULT_CALIBRATION, DEFAULT_CHECKPOINT, PITCH, TILT,
                            StreamPipeline, angular_error, cv2, extract_window, np,
                            render_views_from_disparity, shape_stream_disparity,
                            small_layers, weave_uniforms)
from PIL import Image

BUDGETS = (100000, 125000, 150000, 175000, 200000)
# Blue and red relative to green, in top-origin panel coordinates.
VERTICAL = ((0, 2), (0, -2))
ZERO = ((0, 0), (0, 0))
STATE = local()


def candidates():
    near = []
    for dx in range(-6, 7):
        for dy in range(-6, 7):
            e = PITCH * (dx/1440 - dy*TILT/2560 - 1/4320)
            if abs(e-round(e)) < .012:
                near.append((dx, dy))
    for x, y in near + [(0, 1), (0, 3)]:
        yield ((x, y), (-x, -y))
    # Asymmetric pairs exploit the different luma weights of red and blue.
    for v in near:
        if v != (0, 2):
            yield (v, VERTICAL[1])
            yield (VERTICAL[0], (-v[0], -v[1]))


def tables():
    out = BytesIO()
    Image.new("RGB", (16, 16)).save(out, "JPEG", quality=50)
    base = np.array(list(Image.open(out).quantization.values()), float).reshape(2,8,8)
    # DCT-II bin k corresponds to k/16 cycles per pixel in an 8-point block.
    v, u = np.indices((8,8))
    fx, fy = PITCH*16/1440, abs(PITCH*TILT)*16/2560
    carrier = np.maximum.reduce([np.exp(-((u-k*fx)**2 + (v-k*fy)**2)/1.5) for k in (1,2)])
    result = {"standard": base}
    for strength in (.35, .65):
        for chroma in (.8, 1.25, 2.0):
            a = base.copy()
            a[0] *= 1 - strength*carrier
            a[1] *= chroma
            result[f"carrier-{strength}-{chroma}"] = a
    for chroma in (.55, 1.5, 2.5):
        a = base.copy()
        a[1] *= chroma
        result[f"chroma-{chroma}"] = a
    for power in (0., .15, .3, .65):
        a = base.copy()
        a[0] = 16*(a[0]/16)**power
        result[f"flat-{power}"] = a
        if power <= .3:
            for factor in (.6,1.8):
                b = a.copy()
                b[1] *= factor
                result[f"flat-{power}-chroma-{factor}"] = b
    for protect in (.5, .75):
        a = base.copy()
        a[0, :2, 1:] *= protect
        a[0, 3:, :] *= 1.5
        result[f"horizontal-{protect}"] = a
    return result


TABLES = tables()


def quant(name, q):
    scale = 5000//q if q < 50 else 200-2*q
    return np.clip(np.floor((TABLES[name]*scale+50)/100),1,255).astype(int).reshape(2,64).tolist()


def shift(x, offsets, inverse=False):
    if offsets == ZERO:
        return x
    b, g, r = cv2.split(x)
    sign = -1 if inverse else 1
    def move(channel, xy):
        return np.roll(channel, (sign*xy[1],sign*xy[0]), axis=(0,1))
    return cv2.merge((move(b,offsets[0]),g,move(r,offsets[1])))


def permute(x, inverse=False):
    # Sort each 8x8 cell by relative viewing phase. The same ordering repeats
    # because adding a constant translates phase modulo one cycle.
    v, u = np.indices((8,8))
    order = np.argsort((PITCH*(u/1440 - v*TILT/2560) % 1).ravel())
    if inverse:
        order = np.argsort(order)
    blocks = x.reshape(320,8,180,8,3).transpose(0,2,1,3,4).reshape(-1,64,3)
    return blocks[:,order].reshape(320,180,8,8,3).transpose(0,2,1,3,4).reshape(x.shape)


def fits(src, budgets, fmt, table, optimize):
    rgb = Image.fromarray(cv2.cvtColor(src,cv2.COLOR_BGR2RGB))
    cache = {}
    def encode(q):
        if q not in cache:
            buf = BytesIO()
            params = {"keep_rgb":True} if fmt == "rgb" else {"subsampling":{"444":0,"422":1,"420":2}[fmt]}
            if table == "standard":
                params["quality"] = q
            else:
                params["qtables"] = quant(table,q)
            rgb.save(buf,"JPEG",optimize=optimize,**params)
            cache[q] = buf.getvalue()
        return cache[q]
    low = 1
    for budget in budgets:
        lo, hi = low, 100
        while lo <= hi:
            mid = (lo+hi)//2
            if len(encode(mid)) <= budget:
                lo = mid+1
            else:
                hi = mid-1
        q = max(1,hi)
        blob = encode(q)
        low = q
        header = Image.open(BytesIO(blob))
        if fmt == "rgb":
            assert [c[0] for c in header.layer] == [82,71,66]
        else:
            assert header.layer[0][1:3] == {"444":(1,1),"422":(2,1),"420":(2,2)}[fmt]
        if table != "standard":
            assert list(header.quantization.values()) == quant(table,q)
        yield budget,q,blob


def render(pipe, path, start, frames):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(start))
    fps = cap.get(cv2.CAP_PROP_FPS)
    result = []
    last = -1
    for i in range(frames):
        while last < round(i*fps/24):
            if not cap.grab():
                raise RuntimeError(path)
            last += 1
        frame = extract_window(cv2.cvtColor(cap.retrieve()[1],cv2.COLOR_BGR2RGB))
        d = shape_stream_disparity(pipe.depth_fn(frame),depth=200)
        x = pipe.weaver.weave_layers(small_layers(render_views_from_disparity(frame,d)))
        result.append(x.copy())
        pipe.release_woven(x)
    cap.release()
    return result


def trial(spec, scene, images, ids, budgets, lib):
    name, offsets, fmt, table, optimize, block, temporal = spec
    if not hasattr(STATE,"decoder"):
        STATE.decoder = Decoder(lib)
    decode = STATE.decoder.decode
    refs = {}
    rows = []
    for i,x in enumerate(images):
        src = shift(x,offsets)
        if block:
            src = permute(src)
        if i == 0:
            test = permute(src,True) if block else src
            assert np.array_equal(shift(test,offsets,True),x)
        for budget,q,blob in fits(src,budgets,fmt,table,optimize):
            rec = decode(blob)
            def restore(y):
                return shift(permute(y,True) if block else y,offsets,True)
            y = restore(rec)
            p = cv2.PSNR(x,y)
            a = angular_error(x,y,ids)
            mode = "I"
            if temporal and i:
                prev = refs[budget]
                residual = cv2.addWeighted(src,1,prev,-1,128)
                _,rq,delta = next(fits(residual,[budget],fmt,table,optimize))
                if len(delta) <= budget:
                    alt = cv2.addWeighted(prev,1,decode(delta),1,-128)
                    z = restore(alt)
                    rp = cv2.PSNR(x,z)
                    ra = angular_error(x,z,ids)
                    if rp-ra > p-a or len(blob)>budget:
                        q,blob,rec,p,a,mode = rq,delta,alt,rp,ra,"P"
            if temporal:
                refs[budget] = rec
            rows.append((scene,i,name,budget,q,len(blob),p,a,mode,int(len(blob)<=budget)))
    return rows


def spec(name, offset=VERTICAL, fmt="420", table="standard", optimize=True, block=False, temporal=False):
    return name,offset,fmt,table,optimize,block,temporal


def main(args):
    u = weave_uniforms(DEFAULT_CALIBRATION)
    u.update(pitch=PITCH,tilt=TILT,center=.3076)
    pipe = StreamPipeline(DEFAULT_CHECKPOINT,u)
    ids = pipe.weaver.weave_layers(np.broadcast_to(np.arange(66,dtype=np.uint8)[:,None,None,None],(66,256,140,3)))
    try:
        clips = [(s,render(pipe,path,start,1 if args.tune else args.frames)) for s,path,start in args.clip]
        angular_error(ids,ids,ids)
        with ThreadPoolExecutor(max_workers=args.workers) as pool, open(args.csv,"w",newline="") as outfile:
            writer = csv.writer(outfile)
            writer.writerow("scene frame method budget q bytes psnr angular mode fits".split())
            def sweep(methods,budgets):
                jobs = [(m[0],pool.submit(trial,m,s,images,ids,budgets,args.turbojpeg))
                        for m in methods for s,images in clips]
                scores = {m[0]:[] for m in methods}
                for name,job in jobs:
                    rows = job.result()
                    writer.writerows(rows)
                    outfile.flush()
                    scores[name].extend(row[6]-row[7] if row[-1] else -100 for row in rows)
                return {k:float(np.mean(v)) for k,v in scores.items()}
            if args.tune:
                offsets = {str(pair):pair for pair in candidates()}
                scores = sweep([spec(name,pair) for name,pair in offsets.items()],(150000,175000))
                best = offsets[max(scores,key=scores.get)]
                print("Offsets",best,sorted(scores.items(),key=lambda t:-t[1])[:4],flush=True)
                scores = sweep([spec(t,best,table=t) for t in TABLES],(150000,175000))
                table = max((t for t in TABLES if t != "standard"),key=scores.get)
                print("Tables",sorted(scores.items(),key=lambda t:-t[1]),flush=True)
                Path(args.params).write_text(json.dumps(dict(offsets=best,table=table,
                    q50=quant(table,50)),indent=2))
            else:
                params = json.loads(Path(args.params).read_text())
                best = tuple(tuple(v) for v in params["offsets"])
                table = params["table"]
                assert quant(table,50) == params["q50"]
                methods = [spec("plain420",ZERO),spec("plain444",ZERO,"444"),spec("vertical"),
                           spec("aligned444",best,"444"),spec("aligned422",best,"422"),
                           spec("rgb",ZERO,"rgb"),spec("noHuffOpt",best,optimize=False),
                           spec("customPlain",ZERO,table=table),spec("custom",best,table=table),spec("phaseBlock",best,block=True),
                           spec("temporal",best,temporal=True),spec("combined",best,table=table,temporal=True)]
                if best != VERTICAL:
                    methods.append(spec("best420",best))
                print(sweep(methods,BUDGETS))
    finally:
        pipe.release_woven(ids)
        pipe.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip",action="append",nargs=3,required=True)
    parser.add_argument("--tune",action="store_true")
    parser.add_argument("--frames",type=int,default=6)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--turbojpeg",required=True)
    parser.add_argument("--params",default="measurements/lenticular-params.json")
    parser.add_argument("--csv",required=True)
    main(parser.parse_args())

