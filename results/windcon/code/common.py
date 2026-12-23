import sys; sys.path.insert(0,'/tmp/wc/windcon-HEAD/src')
import windcon.zarr_io as Z; Z.OPEN_DATA_MIRROR=Z.S3_OPEN_DATA
from windcon.zarr_io import ZarrArray
B=Z.S3_OPEN_DATA+'/'
VOL={'paris4':B+'PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2','0139':B+'PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0','0172':B+'PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr/0','1667':B+'PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2'}
