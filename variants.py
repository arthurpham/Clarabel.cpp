from pathlib import Path
import subprocess
s=Path('src/kkt.hpp').read_text()
def packed(s):
    i=s.index('  // Each reach')
    j=s.index('  std::vector<int> row;',i)
    s=s[:i]+'''  // L has no diagonal. If the dimension fits 16 bits of indexing,
  // both a column and the number of earlier rows in it fit in one word.
  // Larger systems keep the full column and use per-column cursors.
  static constexpr unsigned packedLimit = 1u << 16;
  static uint32_t dependency(int column, size_t count) {
    return uint32_t(column) | (uint32_t(count) << 16);
  }
  std::vector<uint32_t> reach;
'''+s[j:]
    s=s.replace('    reach.reserve(K.nonZeros()', '    const bool packed = N <= packedLimit;\n    reach.reserve(K.nonZeros()')
    s=s.replace('reach.push_back({i});','reach.push_back(packed ? dependency(i, colPtr[i + 1]) : uint32_t(i));')
    i=s.index('    next = colPtr;')
    j=s.index('    if (primalStart)',i)
    s=s[:i]+'''    if (packed) {
      for (int k = 0; k < N; ++k)
        for (size_t p = reachPtr[k]; p < reachPtr[k + 1]; ++p) {
          const auto entry = reach[p];
          row[colPtr[entry & 0xffffu] + (entry >> 16)] = k;
        }
    } else {
      next = colPtr;
      for (int k = 0; k < N; ++k)
        for (size_t p = reachPtr[k]; p < reachPtr[k + 1]; ++p)
          row[next[reach[p]]++] = k;
    }
'''+s[j:]
    i=s.index('#ifdef EIGEN_VECTORIZE_SSE2',s.index('  bool factorNumeric('))
    j=s.index('  bool factorSweep(',i)
    s=s[:i]+'''    if (N <= packedLimit)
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
'''+s[j:]
    s=s.replace('if constexpr (!Dependency::cached)','if constexpr (!Packed)')
    s=s.replace('        int i = dep[p].column;', '''        const uint32_t entry = dep[p];
        const int i = int(Packed ? entry & 0xffffu : entry);''')
    s=s.replace('const size_t start = col[i], end = dep[p].position(offsets);','''const size_t start = col[i];
        const size_t end = Packed ? start + (entry >> 16) : offsets[i];''')
    i=s.index('            dep[p + 1].column')
    j=s.index('          const double w = y[i + 1]',i)
    s=s[:i]+'''            (Packed ? dep[p + 1] == dependency(i + 1, length - 1) &&
                          dep[p + 2] == dependency(i + 2, length - 2)
                    : dep[p + 1] == uint32_t(i + 1) &&
                          dep[p + 2] == uint32_t(i + 2) &&
                          offsets[i + 1] - col[i + 1] == length - 1 &&
                          offsets[i + 2] - col[i + 2] == length - 2)) {
'''+s[j:]
    i=s.index('          values[dep[p + 1]')
    j=s.index('          p += 2;',i)
    s=s[:i]+'''          values[col[i + 1] + length - 1] = u;
          values[col[i + 2] + length - 2] = e;
          if constexpr (!Packed) {
            offsets[i] = end + 1;
            ++offsets[i + 1];
            ++offsets[i + 2];
          }
'''+s[j:]
    s=s.replace('        dep[p].advance(offsets);','''        if constexpr (!Packed)
          offsets[i] = end + 1;''')
    s=s.replace('static constexpr unsigned packedLimit = 1u << 16;', 'static constexpr int packedLimit = 1 << 16;')
    return s
def raw(s):
    return s.replace('#if defined(EIGEN_VECTORIZE_SSE2) && (defined(_M_IX86) || defined(__i386__))','#ifdef EIGEN_VECTORIZE_SSE2')
def slot(s):
    a=s.index('    const bool packed =')
    b=s.index('    reach.reserve',a)
    s=s[:a]+s[b:]
    s=s.replace('reach.push_back(packed ? dependency(i, colPtr[i + 1]) : uint32_t(i));','reach.push_back(i);')
    a=s.index('    if (packed) {')
    b=s.index('    if (primalStart)',a)
    s=s[:a]+'''    next = colPtr;
    const bool packed = N <= packedLimit && reach.size() <= packedLimit;
    for (int k = 0; k < N; ++k)
      for (size_t p = reachPtr[k]; p < reachPtr[k + 1]; ++p) {
        auto &entry = reach[p];
        const size_t slot = next[entry]++;
        if (packed)
          entry = dependency(entry, slot);
        row[slot] = k;
      }
'''+s[b:]
    s=s.replace('if (N <= packedLimit)','if (N <= packedLimit && reach.size() <= packedLimit)')
    s=s.replace('Packed ? start + (entry >> 16) : offsets[i]', 'Packed ? (entry >> 16) : offsets[i]')
    s=s.replace('dependency(i + 1, length - 1)', 'dependency(i + 1, col[i + 1] + length - 1)').replace('dependency(i + 2, length - 2)', 'dependency(i + 2, col[i + 2] + length - 2)')
    return s
def generate(d):
    for name,value in d.items():
        Path('variants').mkdir(exist_ok=True)
        Path('variants',name+'.hpp').write_text(value)
if __name__=='__main__':
    generate({'base':s,'pack':packed(s),'raw':raw(s),'both':raw(packed(s)),'slot':slot(packed(s))})
