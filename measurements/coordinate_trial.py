"""One coordinate-descent pass over 128 JPEG divisors, then a disjoint clip test."""
import argparse
import csv
from io import BytesIO
import json
from pathlib import Path

from profile_run import (Decoder, DEFAULT_CALIBRATION, DEFAULT_CHECKPOINT, StreamPipeline, cv2,
                         errors, frames, np, render_views_from_disparity, shape_stream_disparity,
                         small_layers, weave_uniforms)
from lenticular_probe import TABLES, fits, Image, quant, shift, VERTICAL


def views(pipe, path, start, depth, length):
    for c in frames(path,start,length):
        d = shape_stream_disparity(pipe.depth_fn(c),depth=depth)
        x = pipe.weaver.weave_layers(small_layers(render_views_from_disparity(c,d)))
        yield x
        pipe.release_woven(x)


def training_set(pipe, ids, paths):
    """Pack 24 paired 80x80 panel patches on JPEG MCU boundaries."""
    rng = np.random.default_rng(72)
    a, b, labels = [], [], []
    for path in paths:
        for i in range(12):
            y, x = 16*rng.integers(0,155),16*rng.integers(0,85)
            for j, image in enumerate(views(pipe,path,45+60*i,[50,100,150,200][i%4],2)):
                (a,b)[j].append(image[y:y+80,x:x+80].copy())
            labels.append(ids[y:y+80,x:x+80])
    def mosaic(tiles):
        return np.array(tiles).reshape(4,6,80,80,3).transpose(0,2,1,3,4).reshape(320,480,3)
    return [mosaic(a),mosaic(b)], mosaic(labels)


def train(pipe, ids, paths):
    images, labels = training_set(pipe,ids,paths)
    sources = [Image.fromarray(cv2.cvtColor(shift(x,VERTICAL),cv2.COLOR_BGR2RGB)) for x in images]
    previous = np.empty(images[0].shape,np.int16)
    def objective():
        loss = 0.
        for q in (14,21,32):
            for i,(x,src) in enumerate(zip(images,sources)):
                stream = BytesIO()
                src.save(stream, "JPEG", qtables=quant("candidate",q),optimize=True,subsampling=2)
                data = stream.getvalue()
                y = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
                psnr,angular,flicker = errors(x,shift(y,VERTICAL,True),labels,previous,i>0)
                loss += 5*np.log(len(data)) - psnr + angular + .10*flicker
        return float(loss/6)
    table = TABLES["candidate"] = TABLES["flat-0.15-chroma-0.6"].copy()
    base = score = objective()
    changed = 0
    for index in np.random.default_rng(5).permutation(128):
        initial = best = table.flat[index]
        for factor in (.7,1.4):
            table.flat[index] = initial*factor
            cost = objective()
            if cost < score-1e-5:
                score, best = cost, table.flat[index]
        table.flat[index] = best
        changed += int(initial!=best)
    return dict(initial=base,final=score,changed=changed,table=table.tolist())


def run(args):
    u = weave_uniforms(DEFAULT_CALIBRATION)
    u.update(pitch=234.,tilt=-.268,center=.3076)
    pipe = StreamPipeline(DEFAULT_CHECKPOINT,u)
    ids = pipe.weaver.weave_layers(np.broadcast_to(np.arange(66,dtype=np.uint8)[:,None,None,None],(66,2,2,3)))
    decoder = Decoder(args.turbojpeg)
    try:
        result = train(pipe,ids,args.train)
        print(result["initial"],result["final"],result["changed"],flush=True)
        Path(args.output+".json").write_text(json.dumps(result,indent=2))
        with open(args.output+".csv","w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow("start depth frame profile budget bytes q psnr angular flicker".split())
            budgets = (75000,100000,125000,150000,175000,200000)
            for start,depth in [(45,50),(225,100),(540,150),(830,200)]:
                history = {}
                for i,x in enumerate(views(pipe,args.test,start,depth,4)):
                    src = shift(x,VERTICAL)
                    for name in ("flat-0.15-chroma-0.6","candidate"):
                        for budget,q,blob in fits(src,budgets,"420",name,True):
                            y = shift(decoder.decode(blob),VERTICAL,True)
                            key = (name,budget)
                            if not i:
                                history[key] = np.empty(x.shape,np.int16)
                            metrics = errors(x,y,ids,history[key],i>0)
                            writer.writerow([start,depth,i,name,budget,len(blob),q,*metrics])
                f.flush()
                print("validated",start,flush=True)
    finally:
        pipe.release_woven(ids)
        pipe.close()
        decoder.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",nargs=2,required=True)
    p.add_argument("--test",required=True)
    p.add_argument("--turbojpeg",required=True)
    p.add_argument("--output",default="measurements/coordinate-trial")
    run(p.parse_args())

