from pathlib import Path
import sys
variants = ['plain','direct','stackless','scalar','packets','paironly','fused','single','aligned']
sub='''
    if constexpr (Width == 2) {
      for (int j=0;j<N;++j) {
        const auto v = _mm_loadu_pd(data+2*j);
        const size_t end = col[j+1];
        for (size_t p=col[j];p<end;++p) {
          auto *d = data + 2*r[p];
          auto product = _mm_mul_pd(_mm_set1_pd(l[p]), v);
          _mm_storeu_pd(d, _mm_sub_pd(_mm_loadu_pd(d),product));
        }
      }
      for (int j=N-1;j>=0;--j) {
        auto v = _mm_div_pd(_mm_loadu_pd(data+2*j),_mm_set1_pd(pivot[j]));
        const size_t end = col[j+1];
        for (size_t p=col[j];p<end;++p)
          v = _mm_sub_pd(v,_mm_mul_pd(_mm_set1_pd(l[p]),_mm_loadu_pd(data+2*r[p])));
        _mm_storeu_pd(data+2*j,v);
      }
      return;
    }
'''
ssub='''
    if constexpr (Width == 1) {
      for (int j=0;j<N;++j) {
        const auto v = data[j];
        const size_t end = col[j+1];
        for (size_t p=col[j];p<end;++p)
          data[r[p]] -= l[p]*v;
      }
      for (int j=N-1;j>=0;--j) {
        auto v = data[j]/pivot[j];
        const size_t end = col[j+1];
        for (size_t p=col[j];p<end;++p)
          v -= l[p]*data[r[p]];
        data[j]=v;
      }
      return;
    }
'''
res='''
      if constexpr (Width == 2) {
        const auto *xx=sol.data(), *bb=rhs.data();
        auto *zz=res.data();
        auto largest=_mm_setzero_pd();
        auto sign=_mm_set1_pd(-0.);
        for (int j=0;j<N;++j) {
          auto v=_mm_setzero_pd();
          int p=col[j];
          const int end=col[j+1];
          do {
            v=_mm_add_pd(v,_mm_mul_pd(_mm_set1_pd(a[p]),_mm_loadu_pd(xx+2*r[p])));
          } while (++p<end);
          v=_mm_sub_pd(_mm_loadu_pd(bb+2*j),v);
          _mm_storeu_pd(zz+2*j,v);
          largest=_mm_max_pd(_mm_andnot_pd(sign,v),largest);
        }
        Eigen::Array2d m;
        _mm_storeu_pd(m.data(),largest);
        return m;
      }
'''
sres='''
      if constexpr (Width == 1) {
        const auto *xx=sol.data(), *bb=rhs.data();
        auto *zz=res.data();
        for (int j=0;j<N;++j) {
          double v=0;
          int p=col[j];
          const int end=col[j+1];
          do {
            v+=a[p]*xx[r[p]];
          } while (++p<end);
          zz[j]=bb[j]-v;
        }
        return residualNorm<Width>(res);
      }
'''
def generate():
    full=Path('src/kkt.hpp').read_text()
    for name in variants[1:]:
        t=full
        ins=t.index('    for (int j = 0;',t.index('void substitute'))
        end=t.index('  template <int Width>',ins)
        k=t.index('    if (!hasDenseBlocks) {',end)+len('    if (!hasDenseBlocks) {')
        e=t.index('    // Cone Hessians',k)
        if name in ['direct','stackless','single','scalar']:
            b=t[ins:end]
            c=t[k:e]
            if name in ['direct','stackless','single']:
                alias='using Slice = Eigen::Map<Eigen::Array<double,Width,1>>;'
                b='    '+alias+'\n'+b.replace('y.col(j)', 'Slice(data + Width*j)').replace('y.col(r[p])','Slice(data + Width*r[p])')
                c='\n      '+alias+'\n      auto *xx=sol.data(),*bb=rhs.data(),*zz=res.data();'+c.replace('sol.col(r[p])','Slice(xx+Width*r[p])').replace('rhs.col(j)','Slice(bb+Width*j)').replace('res.col(j)','Slice(zz+Width*j)')
                if name in ['stackless','single']:
                    b=b.replace('for (size_t p = col[j]; p < col[j + 1]; ++p)','const size_t end=col[j+1];\n      for (size_t p=col[j];p<end;++p)')
                    c=c.replace('Slice(zz+Width*j) = Slice(bb+Width*j) - t;', 'const auto f = (Slice(bb+Width*j)-t).eval();\n        Slice(zz+Width*j) = f;').replace('norm.max(Slice(zz+Width*j).abs())','norm.max(f.abs())')
                if name=='single': b=ssub+b;c=sres+c
            else:
                b=ssub+b
                c=sres+c
            t=t[:ins]+b+t[end:k]+c+t[e:]
        else:
            b=sub
            c=res
            if name!='paironly':
                b+=ssub
                c+=sres
            if name=='fused':
                c=c.replace('          double v=0;', '          double v=0;').replace('        for (int j=0;j<N;++j) {\n          double v=0;', '        double largest=0;\n        for (int j=0;j<N;++j) {\n          double v=0;').replace('zz[j]=bb[j]-v;', 'zz[j]=bb[j]-v; largest=std::max(largest,std::abs(zz[j]));').replace('return residualNorm<Width>(res);','return Eigen::Array<double,1,1>::Constant(largest);')
            if name=='aligned':
                b=b.replace('loadu_pd','load_pd').replace('storeu_pd','store_pd')
                c=c.replace('loadu_pd','load_pd').replace('storeu_pd','store_pd')
            t=t[:ins]+b+t[ins:k]+c+t[k:]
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
