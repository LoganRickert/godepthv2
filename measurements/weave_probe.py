"""Offline speed probes, no changes to the streamer."""
import sys
from pathlib import Path
import time
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"go-realtime-streaming"/"server"))
from go_realtime_streaming.pipeline import (StreamPipeline,render_views_from_disparity,
    small_layers,extract_window,shape_stream_disparity,BETAS,cv2,np)
from go_realtime_streaming.paths import DEFAULT_CHECKPOINT
from go_realtime_streaming.calibration import weave_uniforms, DEFAULT_CALIBRATION
from go_realtime_streaming.shaders import VERTEX_SHADER
from numba import njit, prange


@njit(parallel=True)
def fused(c,d,betas,order,out):
    # Same 176-wide projection, retain only the winning source index per pixel.
    for y in prange(256):
        src = np.empty(176,np.int32)
        hole = np.empty(176,np.uint8)
        for k in range(66):
            src[:] = -1
            hole[:] = 0
            for i in range(176):
                j = order[y,i] if order is not None else i
                dest = int(np.rint(np.float32(j) - d[y,j]*betas[k]))
                if 0 <= dest < 176:
                    if order is not None or src[dest] < 0 or d[y,j] >= d[y,src[dest]]:
                        src[dest] = j
            x = 0
            while x < 176:
                if src[x] >= 0:
                    x += 1
                    continue
                left = x-1
                while x < 176 and src[x] < 0:
                    x += 1
                if left < 0:
                    fill = src[x] if x < 176 else -1
                elif x == 176 or d[y,src[left]] <= d[y,src[x]]:
                    fill = src[left]
                else:
                    fill = src[x]
                for j in range(left+1,x):
                    src[j] = fill
                    hole[j] = 1
            for j in range(140):
                x = j+18
                for ch in range(3):
                    if src[x] < 0:
                        value = 0
                    elif hole[x]:
                        value = (8 + c[y,src[x-2],ch] + 4*c[y,src[x-1],ch] +
                                 6*c[y,src[x],ch] + 4*c[y,src[x+1],ch] + c[y,src[x+2],ch])//16
                    else:
                        value = c[y,src[x],ch]
                    out[k,255-y,j,ch] = value


LOOKUP = """#version 330
uniform sampler2DArray views;
uniform usampler2D ids;
in vec2 v_texcoord;
out vec4 fragColor;
void main() {
    uvec3 layer = texelFetch(ids,ivec2(gl_FragCoord.xy),0).rgb;
    fragColor = vec4(texture(views,vec3(v_texcoord,layer.x)).b,
                     texture(views,vec3(v_texcoord,layer.y)).g,
                     texture(views,vec3(v_texcoord,layer.z)).r,1.);
}
"""


def run(path):
    u=weave_uniforms(DEFAULT_CALIBRATION)
    u.update(pitch=234.,tilt=-.268,center=.3076)
    p=StreamPipeline(DEFAULT_CHECKPOINT,u)
    w=p.weaver
    idx = w.weave_layers(np.broadcast_to(np.arange(66,dtype=np.uint8)[:,None,None,None],(66,2,2,3)))
    for dx,dy in [(2,2),(6,1),(12,2)]:
        print("same layer %",dx,dy,100*np.mean(idx[dy:,dx:]==idx[:-dy,:-dx]))
    tex=w.context.texture((1440,2560),3,np.ascontiguousarray(idx[::-1]),dtype="u1")
    tex.use(1)
    w.release(idx)
    prog=w.context.program(vertex_shader=VERTEX_SHADER,fragment_shader=LOOKUP)
    prog["views"].value=0
    prog["ids"].value=1
    verts=w.context.buffer(np.array([0,0,1,0,0,1,0,1,1,0,1,1],dtype="f4"))
    lookup=w.context.vertex_array(prog,[(verts,"2f","a_position")])
    original=w.quad
    cap=cv2.VideoCapture(str(path))
    timings=[[],[],[],[],[]]
    out=np.empty((66,256,140,3),np.uint8)
    maxdiff=0
    unsorted=np.empty_like(out)
    diff=0
    for n in range(36):
        ok,frame=cap.read()
        if not ok:
            raise RuntimeError("Need a source video with at least 36 frames")
        c=extract_window(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        d=shape_stream_disparity(p.depth_fn(c),depth=200)
        t=time.perf_counter()
        ref=small_layers(render_views_from_disparity(c,d))
        t1=time.perf_counter()
        fused(c,d,BETAS,np.argsort(d,axis=1),out)
        t2=time.perf_counter()
        fused(c,d,BETAS,None,unsorted)
        timings[4].append((time.perf_counter()-t2)*1000)
        diff+=np.count_nonzero(unsorted!=ref)
        maxdiff=max(maxdiff,cv2.norm(ref.reshape(-1,3),out.reshape(-1,3),cv2.NORM_INF))
        frames=[]
        for j in (n%2,1-n%2):
            w.quad=(original,lookup)[j]
            start=time.perf_counter()
            frames.append(w.weave_layers(ref))
            timings[2+j].append((time.perf_counter()-start)*1000)
        assert np.array_equal(*frames)
        for image in frames:
            w.release(image)
        timings[0].append((t1-t)*1000)
        timings[1].append((t2-t1)*1000)
    print("sorted max difference",maxdiff,"unsorted mismatches",diff,"of",36*out.size)
    print("p50/p95 ms for current views, fused views, current weave, LUT weave, unsorted views")
    print(np.percentile(np.array(timings)[:,6:],[50,95],axis=1))
    cap.release()
    p.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path,nargs="+")
    for path in parser.parse_args().video:
        print(path)
        run(path)

