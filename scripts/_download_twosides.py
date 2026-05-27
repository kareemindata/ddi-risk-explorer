"""Background TwoSides downloader — runs in parallel with GPU training."""
import sys
for s in ('tiledbsoma', 'cellxgene_census', 'gget'):
    sys.modules[s] = type(sys)(s)
from tdc.multi_pred import DDI
print("Starting TwoSides download...")
data = DDI(name='TWOSIDES')
df = data.get_data()
print(f"Done. Rows: {len(df)}")
