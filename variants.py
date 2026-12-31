from pathlib import Path
s=Path('src/kkt.hpp').read_text()
a=s.index('    if (N <= packedLimit)',s.index('  bool factorNumeric('))
b=s.index('  bool factorSweep(',a)
group=s[:a]+'''    if (N <= packedLimit)
      return factorDispatch<true>(reg, retry, localFloor);
    return factorDispatch<false>(reg, retry, localFloor);
  }

  template <bool Packed>
  bool factorDispatch(double reg, bool retry, bool localFloor) {
#ifdef EIGEN_VECTORIZE_SSE2
    if (hasLongColumns && !primalStart)
      return factorSweep<Packed, true>(reg, retry, localFloor);
#endif
    return factorSweep<Packed, false>(reg, retry, localFloor);
  }

  template <bool Packed, bool GroupColumns>
'''+s[b:].replace('if (entry & tripleFlag)','if (GroupColumns && (entry & tripleFlag))')
def compact(s):
    s=s.replace('    std::fill(seen.begin(), seen.end(), 0);','''    std::fill(seen.begin(), seen.end(), 0);
    size_t filled = 0;''')
    s=s.replace('''    for (int k = 0; k < N; ++k)
      for (size_t p = reachPtr[k]; p < reachPtr[k + 1]; ++p) {
        const int i = int(reach[p]);''','''    for (int k = 0; k < N; ++k) {
      const auto begin = reachPtr[k];
      reachPtr[k] = filled;
      for (size_t p = begin; p < reachPtr[k + 1]; ++p) {
        const int i = int(reach[p]);''')
    s=s.replace('''          reach[p] |= tripleFlag;
#endif
      }
    if (primalStart)''','''          reach[p] |= tripleFlag;
#endif
        reach[filled++] = reach[p];
        if (reach[p] & tripleFlag) {
          row[colPtr[i + 1] + seen[i + 1]++] = k;
          row[colPtr[i + 2] + seen[i + 2]++] = k;
          p += 2;
        }
      }
    }
    reachPtr[N] = filled;
    reach.resize(filled);
    if (primalStart)''')
    s=s.replace('          p += 2;\n          continue;','          continue;')
    return s
if __name__=="__main__":
    variants={'simple':s,'dispatch':group,'compact':compact(s)}
    Path("variants").mkdir(exist_ok=True)
    for k,v in variants.items(): Path("variants",k+".hpp").write_text(v)
