from pathlib import Path
import subprocess,sys
variants = ['plain','compact','forward','flat','both','sorted','upperflat','sched','upperseq']

def generate():
    src=Path('src/kkt.hpp')
    full=src.read_text()
    subprocess.run(['git','apply','benchmarks/compact.patch'],check=True)
    compact=src.read_text()
    src.write_text(full)
    for name in variants[1:]:
        t=full if name in ['sorted','flat','forward'] else compact
        fields,init='',''
        place=t.index('    for (int j = 0;',t.index('void substitute'))
        end=t.index('    // Divide',place)
        if name in ['forward','both','upperseq']:
            fields+='  std::vector<int> source;\n'
            init+="""
    source.resize(row.size());
    for (int i=0;i<N;++i)
      std::fill(source.begin()+colPtr[i],source.begin()+colPtr[i+1],i);"""
            t=t[:place]+"""    const auto *s = source.data();
    const auto length = row.size();
    for (size_t p=0; p<length; ++p)
      y.col(r[p]) -= l[p]*y.col(s[p]);
"""+t[end:]
        if name=='sched':
            fields+='  std::vector<int> schedule;\n'
            init+="""
    std::vector<int> levels(N), last(N), counts(1);
    schedule.resize(N);
    for (int i=0;i<N;++i) {
      auto a=colPtr[i],b=colPtr[i+1];
      int wave=last[i];
      for (auto k=a;k<b;++k) wave=std::max(wave,last[row[k]]);
      for (auto k=a;k<b;++k) last[row[k]]=wave+1;
      int key=wave*6+int(std::min<size_t>(5,b-a));
      levels[i]=key;
      if (counts.size()<=key+1) counts.resize(key+2);
      ++counts[key+1];
    }
    for (size_t i=1;i<counts.size();++i) counts[i]+=counts[i-1];
    for (int i=0;i<N;++i) schedule[counts[levels[i]]++]=i;"""
            t=t[:place]+t[place:].replace('for (int j = 0; j < N; ++j) {','for (int j : schedule) {',1).replace('for (int j = N - 1; j >= 0; --j) {','for (int w=N-1;w>=0;--w) { int j=schedule[w];',1)
        if name=='sorted':
            fields+='  std::vector<int> byLength;\n'
            init+="""
    std::array<int,17> freq{};
    const int *c=K.outerIndexPtr();
    byLength.resize(N);
    for (int j=0;j<N;++j) ++freq[1+std::min(15,c[j+1]-c[j])];
    for (int i=1;i<16;++i) freq[i]+=freq[i-1];
    for (int j=0;j<N;++j) byLength[freq[std::min(15,c[j+1]-c[j])]++]=j;"""
            b=t.index('if (!hasDenseBlocks)')
            t=t[:b]+t[b:].replace('for (int j = 0; j < N; ++j) {','for (int j : byLength) {',1)
        if name in ['flat','upperflat','upperseq']:
            fields+='  std::vector<int> owner;\n'
            init+="""
    const int *c=K.outerIndexPtr();
    owner.resize(K.nonZeros());
    for(int j=0;j<N;++j)
      std::fill(owner.begin()+c[j],owner.begin()+c[j+1],j);"""
            b=t.index('    if (!hasDenseBlocks)')
            e=t.index('    // Cone Hessians',b)
            if name=='flat':
                code="""    if (!hasDenseBlocks) {
      res.setZero();
      const int *j=owner.data();
      const int length=K.nonZeros();
      for(int p=0;p<length;++p) res.col(j[p]) += a[p]*sol.col(r[p]);"""
            else:
                code="""    if (pattern.empty()) {
      res.setZero();
      const int *j=owner.data();
      const int length=K.nonZeros();
      for(int p=0;p<length;++p) {
        res.col(j[p]) += a[p]*sol.col(r[p]);
        if(r[p]!=j[p]) res.col(r[p]) += a[p]*sol.col(j[p]);
      }"""
            t=t[:b]+code+"""
      res=rhs-res;
      return residualNorm<Width>(res);
    }
"""+t[e:]
        t=t.replace('  V D, work,',fields+'  V D, work,').replace('row[next[reach[p]]++] = k;', 'row[next[reach[p]]++] = k;'+init)
        root=Path(name)
        root.mkdir(exist_ok=True)
        for f in ['solver.cpp','kkt.hpp','scaling.hpp','conic.hpp']:
            text = t if f=='kkt.hpp' else (Path('src')/f).read_text()
            if f=='solver.cpp':
                text='#define KKT VariantKKT\n'+text
            (root/f).write_text(text)
        with open('CMakeLists.txt','a') as out:
            print(f"""
add_executable({name} benchmarks/driver.cpp {name}/solver.cpp)
target_include_directories({name} PRIVATE src)
target_compile_options({name} PRIVATE /bigobj /Ob3)
target_link_libraries({name} PRIVATE clarabel)""",file=out)
    with open('CMakeLists.txt','a') as out:
        print('add_custom_target(variants ALL DEPENDS benchmark_driver '+' '.join(variants[1:])+')',file=out)

def measure():
    from run_probes import session,ExitStack,random,median
    rng=random.Random(310)
    for problem in ['QRECIPE','QSC205','QPCBLEND','CVXQP1_S','DUAL1','PRIMAL1']:
        with ExitStack() as stack:
            drivers={name:session(stack,name,problem,'cpp',{})[0] for name in variants}
            times={name:[] for name in variants}
            expected=None
            for k in range(46):
                for name in rng.sample(variants,len(variants)):
                    r=drivers[name]()
                    if expected is None: expected=r[:4]
                    if r[:4]!=expected: raise ValueError((problem,name,r,expected))
                    if k>=6: times[name].append(r[4])
            print('TIMES',problem,' '.join(f'{name}={median(t):.2f}' for name,t in times.items()),flush=True)
            print('RATIO',problem,' '.join(f'{name}={median(t)/median(times["plain"]):.5f}' for name,t in times.items()),flush=True)

if __name__=='__main__':
    if len(sys.argv)==1: generate()
    else: measure()
