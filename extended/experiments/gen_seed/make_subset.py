"""Draw the TRTS-style evaluation subset for one sweep output, using the SAME per-class budget as the
fixed main subsets (trts_eval_subsets_fixed/<DS>/manifest.json) and the builder's own sampling code."""
import json, sys, importlib.util
FIX = '/path/to/repo/extended/fix_generation/'
spec = importlib.util.spec_from_file_location('b', FIX + 'build_subsets_fixed.py'); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
ds, src, out = sys.argv[1:4]
m = json.load(open(f'{FIX}trts_eval_subsets_fixed/{ds}/manifest.json'))
canon = m['canonical_classes']; budget = m['common_budget_per_class']
lab = b._label_col_of(src)
counts, total, dropped = b.pass1_count_classes(src, lab, canon)
n_c = {c: min(budget[c], counts[c]) for c in canon}
b.pass2_write_subset_impl(src, lab, canon, counts, n_c, 42, out)
json.dump({'source': src, 'counts': counts, 'n_c': n_c, 'budget_main': budget}, open(out + '.json', 'w'), indent=1)
print(ds, n_c)
