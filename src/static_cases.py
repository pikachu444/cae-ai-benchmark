"""Map private reference labels to the installed static product parameter order."""

from hidennbench.products.chip_package import ChipPackage
from hidennbench.products.housing import Housing

TAGS = {
    "E8": ("e8_chip_warpage", "E8_chip_package_warpage", ChipPackage.PARAMS),
    "E9": ("e9_housing", "E9_housing_press", Housing.PARAMS),
}
