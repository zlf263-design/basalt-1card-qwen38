
import json,urllib.request,time,re,threading,random
import os
K=os.environ.get("STRATA_API_KEY","")
URL="http://127.0.0.1:8080/v1/chat/completions"
LOG=os.path.expanduser("~/.local/share/strata/install/strata-unsloth-ud-iq3_xxs.log")
def chat(prompt, mt, timeout=1800):
    body=json.dumps({"model":"qwen3.8-flash-next-unsloth-ud-iq3_xxs","messages":[{"role":"user","content":prompt}],"max_tokens":mt}).encode()
    r=urllib.request.Request(URL,data=body,headers={"Authorization":"Bearer "+K,"Content-Type":"application/json"})
    t0=time.time(); urllib.request.urlopen(r,timeout=timeout).read(); return time.time()-t0
def timings():
    txt=open(LOG,errors="replace").read()
    return [m.groups() for m in re.finditer(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)", txt)]
def show(tag, before):
    time.sleep(2)
    for g in timings()[before:]:
        reused,read,ms=int(g[1]),int(g[2]),int(g[3])
        rt = read/ms*1000 if ms>0 else 0
        print("%s TIMING prompt=%s reused=%d read=%d read_tok/s=%.0f decode=%s tok/s" % (tag,g[0],reused,read,rt,g[7]), flush=True)
base="霜降之后，园子里的柿子树只剩了稀疏的叶子，风一过就簌簌地响。屋檐下的猫伸了个懒腰，跳上还带一点太阳余温的墙头。灶上的水开了，白汽顶着木盖噗噗地跳。"
pA="写一篇关于四季变化的散文，要求语言优美、细节丰富。"
def mkprompt(n, seed):
    rnd=random.Random(seed)
    return "卷宗%d. " % rnd.randint(0,999999) + (base+" ")*n + "落款%d。" % rnd.randint(0,999999)

print("== S. single decode 3x300 ==", flush=True)
for i in range(3):
    b=len(timings())
    t=chat(pA,300)
    print("s%d wall=%.1fs" % (i+1,t), flush=True)
    show("S%d"%(i+1),b)

print("== S2. single 99K fresh prefill ==", flush=True)
b=len(timings())
t=chat(mkprompt(1600,44),24)
print("s2 wall=%.1fs" % t, flush=True)
show("S2",b)

print("== A. dual decode 2x300 x3 ==", flush=True)
pB="写一篇关于城市夜景的随笔，要求画面感强、情绪细腻，要有街道、灯光、行人的具体描写。"
for i in range(3):
    b=len(timings()); res={}
    def w(k,p): res[k]=chat(p,300)
    t0=time.time()
    ts=[threading.Thread(target=w,args=("A",pA)),threading.Thread(target=w,args=("B",pB))]
    [t.start() for t in ts]; [t.join() for t in ts]
    print("round%d wall=%.1fs A=%.1fs B=%.1fs" % (i+1,time.time()-t0,res["A"],res["B"]), flush=True)
    show("A%d"%(i+1),b)

print("== B. dual fresh prefill 24K + 99K ==", flush=True)
b=len(timings()); res={}
def w1(): res["s"]=chat(mkprompt(400,55),24)
def w2(): res["l"]=chat(mkprompt(1600,66),24)
t0=time.time()
ts=[threading.Thread(target=w1),threading.Thread(target=w2)]
[t.start() for t in ts]; [t.join() for t in ts]
print("wall=%.1fs short=%.1fs long=%.1fs" % (time.time()-t0,res["s"],res["l"]), flush=True)
show("B",b)

print("== C. mix fresh: 99K prefill + decode ==", flush=True)
b=len(timings()); res={}
def w3(): res["p"]=chat(mkprompt(1600,77),24)
def w4(): res["d"]=chat(pA,300)
t0=time.time()
ts=[threading.Thread(target=w3),threading.Thread(target=w4)]
[t.start() for t in ts]; [t.join() for t in ts]
print("wall=%.1fs prefill=%.1fs decode=%.1fs" % (time.time()-t0,res["p"],res["d"]), flush=True)
show("C",b)
print("BENCH4_DONE",flush=True)
