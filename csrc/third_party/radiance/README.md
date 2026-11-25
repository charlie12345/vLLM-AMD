# Imported from radiance

Files in this directory are copied unchanged from radiance's libhalo, the Strix Halo (gfx1151)
kernel library:

- source: https://github.com/hcharbonnier/radiance-rdna3 (a fork of Deadcode's radiance)
- commit: f3e4893f71e6892e693501080afada9afe3769aa
- files:
  - `libhalo/halo_wmma.h`: the wave32 WMMA fragment layout for gfx1151, measured on the part
  - `libhalo/halo_common.h`: the shared device helpers it includes
- licence: Apache-2.0 (LICENSE)
- copyright: Deadcode and the radiance contributors (NOTICE)

Any later change to these files is made in a separate commit, and the commit message says so.
