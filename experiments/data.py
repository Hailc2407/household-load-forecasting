"""Download the two Fluvius files (about 89 MB) and build the panel of the 300 standard households.

Output: data/raw/fluvius_*.csv and data/fluvius_standard_2022.npz
"""
import common

from loadcast.data import PANEL_SHA256, build_panel, download


def main() -> None:
    download(common.RAW)
    panel = build_panel(common.RAW)
    if panel.sha256() != PANEL_SHA256:
        raise ValueError(f"panel checksum {panel.sha256()} differs from {PANEL_SHA256}")
    panel.save(common.PANEL)
    print(f"{panel.kwh.shape[2]} households, {panel.kwh.shape[0]} days -> {common.PANEL.relative_to(common.ROOT)}")


if __name__ == "__main__":
    main()
