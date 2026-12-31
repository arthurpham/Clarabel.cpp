"""One-off ordering probes for sparse QPs. No changes to the distributed library."""
from pathlib import Path
import sys

body=r'''
  bool tryLeafOrder(const M &lower) {
    const auto *mode = std::getenv("CLARABEL_ORDER_TRIAL");
    if (!mode || mode[0]=='b' || N < 64 || !pattern.empty() ||
        lower.nonZeros() > 4 * int64_t(N))
      return false;
    const auto *r=lower.innerIndexPtr(), *col=lower.outerIndexPtr();
    auto *index=diag.data();
    for (int j=0;j<n;++j)
      for (int p=col[j]+1;p<col[j+1];++p)
        ++index[r[p]];
    int leaf=0;
    for (int i=n;i<N;++i)
      leaf+=index[i]==1;
    if (3 * int64_t(leaf) <= N)
      return false;
    int l=0;
    if (mode[0]=='a' || mode[0]=='r') {
      Eigen::AMDOrdering<int>{}(lower.selfadjointView<Eigen::Lower>(), perm);
      std::vector<int> tmp(N);
      int m=leaf;
      for(int j=0;j<N;++j) {
         int i=perm.indices()[j];
         tmp[i>=n && index[i]==1 ? l++ : m++]=i;
      }
      std::copy(tmp.begin(),tmp.end(),perm.indices().data());
    } else {
      M core(N-leaf,N-leaf);
      core.reserve(lower.nonZeros()-2*leaf);
      auto *out = perm.indices().data();
      std::vector<int> original(N-leaf);
      int m=0;
      for(int j=0;j<N;++j) {
        if(j>=n && index[j]==1) {
           index[j]=-1;
           out[l++]=j;
        } else {
           index[j]=m;
           original[m++]=j;
        }
      }
      for (int j=0;j<n;++j) {
        core.startVec(j);
        for (int p=col[j];p<col[j+1];++p)
          if (index[r[p]]>=0)
             core.insertBack(index[r[p]],j) = lower.valuePtr()[p];
      }
      for(int j=n;j<N-leaf;++j){
        core.startVec(j);
        core.insertBack(j,j)=0;
      }
      core.finalize();
      Eigen::PermutationMatrix<Eigen::Dynamic> q;
      Eigen::AMDOrdering<int>{}(core.selfadjointView<Eigen::Lower>(), q);
      for (int j=0;j<N-leaf;++j)
         out[leaf+j]=original[q.indices()[j]];
    }
    if (mode[0]=='r'||mode[0]=='s') {
      auto *out=perm.indices().data();
      for(int j=leaf;j<N;++j)
        if(out[j]<n)index[out[j]]=j;
      for(int j=0;j<n;++j)
        for(int p=col[j]+1;p<col[j+1];++p)
          if(r[p]>=n) index[r[p]]=index[j];
      std::sort(out,out+leaf,[&](int a,int b) {
        return index[a]!=index[b] ? index[a]<index[b] : a<b;});
    }
    return true;
  }
'''

def instrument(folder):
    kkt=folder/'kkt.hpp'
    text=kkt.read_text()
    anchor='      Eigen::AMDOrdering<int>{}(lower'
    assert text.count(anchor)==1
    text=text.replace(anchor,'      if(!equalityOnly && tryLeafOrder(lower)) return;\n'+anchor)
    text=text.replace('  static constexpr int exactLimit',body+'  static constexpr int exactLimit')
    kkt.write_text('#include <cstdlib>\n'+text)

if __name__=='__main__':
    instrument(Path(sys.argv[1]))
