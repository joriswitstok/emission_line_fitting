#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module for emission line class and database.

Joris Witstok, 18 May 2020
"""

import warnings
import numpy as np
import seaborn as sns

# Convert to and from roman numerals (from http://code.activestate.com/recipes/81611-roman-numerals/)

numeral_map = tuple(zip(
    (1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1),
    ('M', 'CM', 'D', 'CD', 'C', 'XC', 'L', 'XL', 'X', 'IX', 'V', 'IV', 'I')
))

def int_to_roman(i):
    result = []
    for integer, numeral in numeral_map:
        count = i // integer
        result.append(numeral * count)
        i -= integer * count
    return "".join(result)

def roman_to_int(n):
    i = result = 0
    for integer, numeral in numeral_map:
        while n[i:i + len(numeral)] == numeral:
            result += integer
            i += len(numeral)
    return result



# Overview of lines
# 
# All wavelengths are in vacuum. Unless stated otherwise in the comments they come from the CHIANTI database
# (https://www.chiantidatabase.org), version 11.0.2 (checked 16 October 2026). Exceptions, where CHIANTI's
# model does not include the transition or its wavelength is less precise:
#   - H I lines with upper level n > 5 (CHIANTI h_1 stops at n = 5): NIST ASD fine-structure-averaged Ritz wavelengths
#   - O I 8446 triplet and O I 11290 (CHIANTI o_1 stops at 3s): NIST ASD
#   - Fe II 1608 (ISM absorption): NIST ASD (Morton 2003 value)
#   - Na I D and Mg I b (stellar absorption; CHIANTI does not model na_1 and mg_1): NIST ASD Ritz wavelengths
#   - C IV 4658 (Wolf-Rayet blue bump, n = 6 - 5; CHIANTI c_4 has only theoretical energies for n = 6): NIST ASD
#     observed wavelength
#   - H I lines with upper level n > 10 (H11-H13, Pa8-Pa12, Br9-Br11, Brdelta): Rydberg formula with the reduced-mass
#     Rydberg constant (within 0.1 A of the NIST fine-structure averages)
#   - C II] 2324-2329 (CHIANTI lacks two components) and [Fe II] 4289, 4360, 4415 (from the a6S level, absent from CHIANTI fe_2) and 7157: NIST ASD
#   - Permitted (Lya-pumped) Fe II lines at 9078-11129 A (from levels absent from CHIANTI fe_2): NIST ASD Ritz wavelengths,
#     matching the lines reported by Kokorev et al. (2026); those at 8228-8490 A are left out, as their identification is ambiguous
# The lines added from a systematic CHIANTI scan of the nebular lines of H, He, C, N, O, Ne, Mg, Si, S, Ar, Ca and Fe
# (19 October 2026) carry a note where blending matters
#   - [O III] 52 and 88 micron: from the NIST ground-term energies (113.178, 306.174 cm^-1); CHIANTI 11.0.2 recomputed
#     these from energies rounded to 0.1 cm^-1, giving values that are off by ~0.02% (CHIANTI 10.0.2 agreed with NIST)
# He I multiplets are given as the emissivity-weighted mean of their fine-structure components (CHIANTI 11.0.2)
# 
#       Species     Wavelength(s)                   Origin       Kind            Alternative names   Color                               Forbidden line?                 Comments
#
#                                                                Emission/       E.g. Lya                                                Y: yes, N: no,
#                                                                 absorption/                                                            S: semi
#                                                                 both

lines_lib = [

        # Nebular lines: UV (NIII consists of one doublet ground transition and a triplet)

        ("HeII",    (1084.969,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "Mean of 7 components (5->2)"),
        ("HI",      (1215.6701,),                                    "nebular",   "both",       "Lya",      sns.color_palette("Set2", 8)[3],   ('N',),                    ""),
        ("NV",      (1238.821, 1242.804),                            "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N', 'N'),                ""),
        ("OI",      (1304.858, 1306.029),                            "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[8],  ('N', 'N'),                "Fluorescent O I* 1305, 1306 (from the excited fine-structure levels 3P1 and 3P0), which escape the ISM unlike O I 1302"),
        ("SiII",    (1309.276,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[8],  ('N',),                    "Fluorescent Si II* 1309 (to the excited fine-structure level 2P3/2), 63% of the decays of the upper level of Si II 1304 (NIST A values)"),
        ("CII",     (1335.662, 1335.707),                            "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N', 'N'),                "Fluorescent C II* 1335.66, 1335.71 (to the excited fine-structure level 2P3/2), partners of the C II 1334 resonance line (1335.66 shares its upper level 2D3/2, 17% of its decays by NIST A values); unresolved by NIRSpec"),
        ("OIV",     (1397.226, 1399.776, 1401.163, 1404.806, 1407.384),"nebular",   "emission",   None,       sns.color_palette("Set2", 8)[4],   ('S', 'S', 'S', 'S', 'S'), "O IV] intercombination multiplet, blended with Si IV 1394, 1403 (CHIANTI scan, October 2026)"),
        ("NIV",     (1483.327, 1486.503),                            "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[5],   ('Y', 'S'),                ""),
        ("SiII",    (1533.431,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[8],  ('N',),                    "Fluorescent Si II* 1533 (from the excited fine-structure level 2P3/2), partner of the Si II 1526 resonance line"),
        ("CIV",     (1548.187, 1550.772),                            "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[5],   ('N', 'N'),                ""),
        ("NeIV",    (1601.452, 1601.614),                            "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[5],   ('Y', 'Y'),                ""),
        ("HeII",    (1640.42,),                                      "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "Mean wavelength of 7 transitions (3->2)"),
        ("OIII",    (1660.809, 1666.150),                            "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[4],   ('S', 'S'),                ""),
        ("NIV",     (1718.538,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[5],   ('N',),                    ""),
        ("NIII",    (1746.822, 1748.646, 1749.674,  1752.160, 1753.995),"nebular",   "emission",   None,       sns.color_palette("Set1", 9)[4],   ('S', 'S', 'S', 'S', 'S'), ""),
        ("SiII",    (1808.013, 1816.928, 1817.451),                  "nebular",   "both",       None,       sns.color_palette("Set3", 14)[8],  ('N', 'N', 'N'),           "Si II 1808 (ISM absorption) and fluorescent Si II* 1817 emission"),
        ("AlIII",   (1854.716, 1862.791),                            "nebular",   "both",       None,       sns.color_palette("Set3", 14)[11], ('N', 'N'),                "Resonance doublet (BLR emission in AGN, ISM absorption)"),
        ("SiIII",   (1882.7070, 1892.029),                           "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[2],   ('Y', 'S'),                ""),
        ("CIII",    (1906.683, 1908.734),                            "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[1],   ('Y', 'S'),                ""),
        ("NII",     (2139.683, 2143.448),                            "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[5],   ('S', 'S'),                "N II] intercombination doublet"),
        ("OIII",    (2321.667,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[4],   ('Y',),                    "[O III] 2321, blended with C II] 2326"),
        ("CII",     (2324.236, 2325.430, 2326.133, 2327.665, 2328.863),"nebular",   "emission",   None,       sns.color_palette("Set2", 8)[2],   ('S', 'S', 'S', 'S', 'S'), "C II] intercombination multiplet; NIST ASD Ritz wavelengths (CHIANTI lacks two components)"),
        ("SiII",    (2335.123, 2335.321, 2344.920, 2350.892),        "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[8],  ('S', 'S', 'S', 'S'),      "Si II] intercombination multiplet, blended with C II] 2326"),
        ("NeIV",    (2422.393, 2425.013),                            "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[5],   ('Y', 'Y'),                ""),
        ("OII",     (2470.972, 2471.094),                            "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[2],   ('Y', 'Y'),                "[O II] 2471 doublet (unresolved)"),
        ("HeII",    (2734.106,),                                     "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[3],   ('N',),                    "gA-weighted mean of 13 components (6->3); not in CHIANTI (n <= 5), NIST ASD"),
        ("MgII",    (2796.352, 2803.531),                            "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[3],   ('N', 'N'),                ""),
        ("HeI",     (2945.965,),                                     "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[3],   ('N',),                    "Mean of 3 components (2s 3S - 5p 3P)"),
        ("HeI",     (3188.665,),                                     "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[3],   ('N',),                    "Mean of 3 components (2s 3S - 4p 3P)"),
        ("HeII",    (3204.0016,),                                    "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[3],   ('N',),                    "Mean wavelength of 10 transitions (5->3)"),
        ("NeV",     (3346.776,),                                     "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[3],   ('Y',),                    "0.37 x [Ne V] 3426"),
        ("NeV",     (3426.8640,),                                    "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[3],   ('Y',),                    ""),

        # Nebular lines: optical

        ("OII",     (3727.088, 3729.840),                            "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[2],   ('Y', 'Y'),                ""),
        ("HI",      (3735.467,),                                     "nebular",   "emission",   "H13",      sns.color_palette("Set1", 9)[1],   ('N',),                    "Rydberg formula with reduced mass (within 0.1 A of NIST)"),
        ("HI",      (3751.255,),                                     "nebular",   "emission",   "H12",      sns.color_palette("Set1", 9)[1],   ('N',),                    "Rydberg formula with reduced mass (within 0.1 A of NIST)"),
        ("FeVII",   (3760.244,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "Coronal line (AGN)"),
        ("HI",      (3771.739,),                                     "nebular",   "emission",   "H11",      sns.color_palette("Set1", 9)[1],   ('N',),                    "Rydberg formula with reduced mass (within 0.1 A of NIST)"),
        ("HI",      (3798.987,),                                     "nebular",   "emission",   "H10",      sns.color_palette("Set1", 9)[1],   ('N',),                    ""),
        ("HI",      (3836.485,),                                     "nebular",   "emission",   "H9",       sns.color_palette("Set1", 9)[1],   ('N',),                    ""),
        ("NeIII",   (3869.849, 3968.585),                            "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[2],   ('Y', 'Y'),                ""),
        ("HeI",     (3889.745,),                                     "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[3],   ('N',),                    "Mean of 3 components (2s 3S - 3p 3P); blended with H8"),
        ("HI",      (3890.166,),                                     "nebular",   "emission",   "H8",       sns.color_palette("Set1", 9)[1],   ('N',),                    ""),
        ("HI",      (3971.198,),                                     "nebular",   "emission",   "Hepsilon", sns.color_palette("Set1", 9)[1],   ('N',),                    ""),
        ("HeI",     (4027.347,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "Mean of 6 components (2p 3P - 5d 3D)"),
        ("SII",     (4069.749, 4077.500),                            "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[0],   ('Y', 'Y'),                "[S II] 4069, 4077 doublet (2.5:1 at low density), blended with Hdelta at low resolution"),
        ("HI",      (4102.892,),                                     "nebular",   "emission",   "Hdelta",   sns.color_palette("Set1", 9)[1],   ('N',),                    ""),
        ("HeI",     (4144.928,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "2p 1P - 6d 1D; not in CHIANTI (n <= 5), NIST ASD value"),
        ("FeII",    (4178.373,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] (a4G - a4F), seen in the LRD of D'Eugenio et al. (2025)"),
        ("FeII",    (4245.164,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] (a4G - a4F), seen in the LRD of D'Eugenio et al. (2025)"),
        ("FeII",    (4278.033,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] (a4G - a4F), seen in the LRD of D'Eugenio et al. (2025)"),
        ("FeII",    (4288.600,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] 4289 (a6S5/2 - a6D9/2), NIST ASD (not in CHIANTI fe_2), seen in the LRD of D'Eugenio et al. (2025)"),
        ("FeII",    (4307.101,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] (a4G - a4F), seen in the LRD of D'Eugenio et al. (2025)"),
        ("FeII",    (4320.834,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] (a4G - a4F), seen in the LRD of D'Eugenio et al. (2025)"),
        ("HI",      (4341.692,),                                     "nebular",   "emission",   "Hgamma",   sns.color_palette("Set1", 9)[1],   ('N',),                    ""),
        ("FeII",    (4360.559,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] 4360 (a6S5/2 - a6D7/2), NIST energies (not in CHIANTI fe_2); blended with [O III] 4364 at low resolution, seen in the LRD of D'Eugenio et al. (2025)"),
        ("OIII",    (4364.449,),                                     "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[2],   ('Y',),                    ""),
        ("HeI",     (4389.162,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "2p 1P - 5d 1D"),
        ("FeII",    (4415.021,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] 4415 (a6S5/2 - a6D5/2), NIST energies (not in CHIANTI fe_2); 4360/4415 = 1.436 (same upper level), seen in the LRD of D'Eugenio et al. (2025)"),
        ("HeI",     (4472.757,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "Mean of 6 components (2p 3P - 4d 3D)"),
        ("HeII",    (4542.86,),                                      "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "9->4 (weak); not in CHIANTI or NIST, hydrogenic estimate accurate to ~0.05 A"),
        ("FeIII",   (4659.355,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "Strongest optical [Fe III] line"),
        ("HeII",    (4687.115,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "Strongest of 13 components (4->3)"),
        ("FeIII",   (4702.850,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    ""),
        ("ArIV",    (4712.691, 4741.494),                            "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('Y', 'Y'),                "[Ar IV] 4711 is blended with He I 4713"),
        ("FeIII",   (4735.230,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    ""),
        ("FeIII",   (4756.017,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    ""),
        ("FeII",    (4815.880,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] (b4F - a4F), seen in the LRD of D'Eugenio et al. (2025)"),
        ("HI",      (4862.71,),                                      "nebular",   "emission",   "Hbeta",    sns.color_palette("Set1", 9)[1],   ('N',),                    ""),
        ("FeIII",   (4882.360,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "Blended with Hbeta at low resolution"),
        ("FeII",    (4890.982,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] (b4P - a6D), seen in the LRD of D'Eugenio et al. (2025)"),
        ("FeII",    (4906.709,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] (b4F - a4F), seen in the LRD of D'Eugenio et al. (2025)"),
        ("HeI",     (4923.305,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "2p 1P - 4d 1D"),
        ("OIII",    (4932.596, 4960.293, 5008.239),                  "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[2],   ('Y', 'Y', 'Y'),           ""),
        ("FeIII",   (4988.601,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "Low-density line, blended with [O III] 5008 at low resolution"),
        ("HeI",     (5017.077,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "2s 1S - 3p 1P"),
        ("FeII",    (5044.926,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] (b4F - a4F), seen in the LRD of D'Eugenio et al. (2025)"),
        ("FeII",    (5160.214,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "Close to [Fe II] 5159.437 and [Fe VII] 5160; the [Fe II] line seen in the LRD of D'Eugenio et al. (2025), who attribute the reported [Fe VII] 5160 of LRDs to it"),
        ("NI",      (5199.349, 5201.705),                            "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[0],   ('Y', 'Y'),                ""),
        ("FeII",    (5263.085,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] (a4H - a4F), seen in the LRD of D'Eugenio et al. (2025)"),
        ("FeIII",   (5271.870,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    ""),
        ("FeII",    (5274.814,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] (b4P - a4F), close to [Fe III] 5272, seen in the LRD of D'Eugenio et al. (2025)"),
        ("HeII",    (5413.02,),                                      "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "7->4; not in CHIANTI or NIST, hydrogenic estimate accurate to ~0.05 A"),
        ("FeVII",   (5722.788,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "Coronal line (AGN)"),
        ("NII",     (5756.191,),                                     "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[0],   ('Y',),                    "Auroral [N II] line (temperature diagnostic)"),
        ("HeI",     (5877.290,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "Mean of 6 components (2p 3P - 3d 3D)"),
        ("FeVII",   (6088.558,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "Coronal line (AGN)"),
        ("OI",      (6302.046, 6365.536, 6393.50),                   "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[1],   ('Y', 'Y', 'Y'),           ""),
        ("SIII",    (6313.649,),                                     "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[0],   ('Y',),                    ""),
        ("FeX",     (6376.290,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "Coronal line (AGN), 510 km/s from [O I] 6366"),
        ("NII",     (6549.861, 6585.273),                            "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[0],   ('Y', 'Y'),                ""),
        ("HI",      (6564.60,),                                      "nebular",   "emission",   "Halpha",   sns.color_palette("Set1", 9)[1],   ('N',),                    ""),
        ("HeI",     (6679.995,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "2p 1P - 3d 1D"),
        ("SII",     (6718.295, 6732.674),                            "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[0],   ('Y', 'Y'),                ""),
        ("HeI",     (7067.199,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "Mean of 3 components (2p 3P - 3s 3S)"),
        ("ArIII",   (7137.757, 7753.243),                            "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('Y', 'Y'),                "Both from the 1D2 level: fixed ratio 7753/7138 = 0.240 (CHIANTI A-values)"),
        ("FeII",    (7157.147,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    "[Fe II] 7157 (a4F - a2G), NIST ASD (not in CHIANTI fe_2), seen in the LRD of Kokorev et al. (2026; as Fe II 7156)"),
        ("HeI",     (7283.357,),                                     "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "2p 1P - 3s 1S"),
        ("CaII",    (7293.478, 7325.905),                            "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[4],  ('Y', 'Y'),                "[Ca II] doublet (shocks, AGN, LRDs), inside the [O II] 7320-7332 quadruplet"),
        ("OII",     (7321.127, 7322.199,  7331.755, 7332.830),       "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[1],   ('Y', 'Y', 'Y', 'Y'),      ""),
        ("NiII",    (7379.861,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[9],  ('Y',),                    "[Ni II] 7380 (a2D5/2 - a2F7/2)"),
        ("OI",      (8448.57, 8448.68, 8449.08),                     "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[1],   ('N', 'N', 'N'),           "3s 3S - 3p 3P; not in CHIANTI, NIST ASD values"),
        ("HI",      (8752.928,),                                     "nebular",   "emission",   "Pa12",     sns.color_palette("Set1", 9)[1],   ('N',),                    "Rydberg formula with reduced mass (within 0.1 A of NIST)"),
        ("HI",      (8865.270,),                                     "nebular",   "emission",   "Pa11",     sns.color_palette("Set1", 9)[1],   ('N',),                    "Rydberg formula with reduced mass (within 0.1 A of NIST)"),
        ("HI",      (9017.440,),                                     "nebular",   "emission",   "Pa10",     sns.color_palette("Set1", 9)[1],   ('N',),                    "Rydberg formula with reduced mass (within 0.1 A of NIST); blended with [S III] 9069 at low resolution"),
        ("SIII",    (9070.048, 9532.252),                            "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[0],   ('Y', 'Y'),                ""),
        ("FeII",    (9078.029,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Lya-pumped Fe II (e4D 5s - 5p; Sigut & Pradhan 2003), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("FeII",    (9079.885,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Lya-pumped Fe II (e4D 5s - 5p; Sigut & Pradhan 2003), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("FeII",    (9125.439,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Lya-pumped Fe II (e4D 5s - 5p; Sigut & Pradhan 2003), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("FeII",    (9134.892,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Lya-pumped Fe II (e4D 5s - 5p; Sigut & Pradhan 2003), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("FeII",    (9178.438,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Lya-pumped Fe II (e4D 5s - 5p; Sigut & Pradhan 2003), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("FeII",    (9180.577,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Lya-pumped Fe II (e4D 5s - 5p; Sigut & Pradhan 2003), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("FeII",    (9199.446,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Lya-pumped Fe II (e4D 5s - 5p; Sigut & Pradhan 2003), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("FeII",    (9205.702,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Lya-pumped Fe II (e4D 5s - 5p; Sigut & Pradhan 2003), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("FeII",    (9213.434,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Lya-pumped Fe II (e4D 5s - 5p; Sigut & Pradhan 2003), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("HI",      (9231.604,),                                     "nebular",   "emission",   "Pa9",      sns.color_palette("Set1", 9)[1],   ('N',),                    "Rydberg formula with reduced mass (within 0.1 A of NIST)"),
        ("FeII",    (9299.471,),                                     "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Lya-pumped Fe II (e4D 5s - 5p; Sigut & Pradhan 2003), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("HI",      (9548.649,),                                     "nebular",   "emission",   "Pa8",      sns.color_palette("Set1", 9)[1],   ('N',),                    "Rydberg formula with reduced mass (within 0.1 A of NIST); 540 km/s from [S III] 9532"),
        ("CI",      (9826.800, 9852.939),                            "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[0],   ('Y', 'Y'),                ""),
        ("FeII",    (10000.339,),                                    "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Fe II 1 micron line (z4F - b4G), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("HI",      (10052.12,),                                     "nebular",   "emission",   "Padelta",  sns.color_palette("Set1", 9)[1],   ('N',),                    ""),
        ("HeII",    (10126.385,),                                    "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "gA-weighted mean of 19 components (5->4), NIST ASD; CHIANTI gives 10126.44"),
        ("SII",     (10289.549, 10323.317,  10339.241, 10373.336),   "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[1],   ('Y', 'Y', 'Y', 'Y'),      ""),
        ("NI",      (10400.587, 10401.006,  10410.021, 10410.440),   "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[0],   ('Y', 'Y', 'Y', 'Y'),      ""),
        ("FeII",    (10493.820,),                                    "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Fe II 1 micron line (z4F - b4G), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("FeII",    (10504.380,),                                    "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Fe II 1 micron line (z4F - b4G), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("HeI",     (10833.138,),                                    "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "Mean of 3 components (2s 3S - 2p 3P); strongest component at 10833.307"),
        ("HI",      (10941.082,),                                    "nebular",   "emission",   "Pagamma",  sns.color_palette("Set1", 9)[1],   ('N',),                    "NIST ASD fine-structure-averaged value"),
        ("FeII",    (11128.640,),                                    "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('N',),                    "Fe II 1 micron line (z4F - b4G), NIST ASD Ritz, seen in the LRD of Kokorev et al. (2026)"),
        ("OI",      (11290.0,),                                      "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[1],   ('N',),                    "3p 3P - 3d 3D, 6 components 11289.4-11290.4; not in CHIANTI, NIST ASD"),
        ("PII",     (11471.3, 11886.1),                              "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[9],  ('Y', 'Y'),                "[P II] 1D2 - 3P1, 3P2 (NIST level energies; not in CHIANTI); shocks and supernova remnants"),
        ("NiII",    (11913.413,),                                    "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[9],  ('Y',),                    "[Ni II] 11913 (a2D5/2 - a4F9/2), 27 A from [P II] 11886; very low critical density (A = 7.5e-6 s^-1)"),
        ("FeII",    (12570.238, 13209.151, 16439.981),               "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y', 'Y', 'Y'),           "Same upper level (a4D7/2): ratios of 0.267 and 0.510 to 12570 with the A-values of Tayal & Zatsarinny (2018; CHIANTI gives 0.272 and 0.259, observations ~0.7-1 for 16440); strongest near-infrared [Fe II] lines (shocks, AGN)"),
        ("HeI",     (12788.436,),                                    "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "Mean of 6 components (3d 3D - 5f 3F)"),
        ("HI",      (12821.559,),                                    "nebular",   "emission",   "Pabeta",   sns.color_palette("Set1", 9)[1],   ('N',),                    ""),
        ("HI",      (16811.179,),                                    "nebular",   "emission",   "Br11",     sns.color_palette("Set1", 9)[1],   ('N',),                    "Rydberg formula with reduced mass"),
        ("HI",      (17366.921,),                                    "nebular",   "emission",   "Br10",     sns.color_palette("Set1", 9)[1],   ('N',),                    "Rydberg formula with reduced mass"),
        ("HI",      (18179.158,),                                    "nebular",   "emission",   "Br9",      sns.color_palette("Set1", 9)[1],   ('N',),                    "Rydberg formula with reduced mass"),
        ("HeII",    (18641.866,),                                    "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[0],   ('N',),                    "gA-weighted mean of 25 components (6->5); not in CHIANTI (n <= 5), NIST ASD"),
        ("HI",      (18756.086,),                                    "nebular",   "emission",   "Paalpha",  sns.color_palette("Set1", 9)[1],   ('N',),                    ""),
        ("HI",      (19450.951,),                                    "nebular",   "emission",   "Brdelta",  sns.color_palette("Set1", 9)[1],   ('N',),                    "Rydberg formula with reduced mass"),

        # Absorption lines

        ("CIII",    (1175.64,),                                      "stellar",   "absorption", None,       sns.color_palette("Set3", 14)[3],  ('N',),                    "Mean wavelength of 6 transitions"),
        ("SiII",    (1260.422, 1264.738, 1265.002),                  "ISM",       "absorption", None,       sns.color_palette("Set3", 14)[8],  ('N', 'N', 'N'),           ""),
        ("OI",      (1302.168,),                                     "ISM",       "absorption", None,       sns.color_palette("Set3", 14)[8],  ('N',),                    "O I 1302 resonance line (from the ground level 3P2)"),
        ("SiII",    (1304.370,),                                     "ISM",       "absorption", None,       sns.color_palette("Set3", 14)[8],  ('N',),                    "Si II 1304 resonance line (from the ground level 2P1/2), sharing its upper level (3s 3p2 2S1/2) with Si II* 1309"),
        ("CII",     (1334.532,),                                     "ISM",       "absorption", None,       sns.color_palette("Set3", 14)[11], ('N',),                    "C II 1334 resonance line (from the ground level 2P1/2), sharing its upper level (2s 2p2 2D3/2) with C II* 1335.66"),
        ("OIV",     (1338.615, 1342.990, 1343.514),                  "stellar",   "absorption", None,       sns.color_palette("Set3", 14)[9],  ('N', 'N', 'N'),           ""),
        ("OV",      (1371.296,),                                     "stellar",   "absorption", None,       sns.color_palette("Set3", 14)[7],  ('N',),                    ""),
        ("SiIV",    (1393.7550, 1402.770),                           "ISM",       "both",       None,       sns.color_palette("Set3", 14)[8],  ('N', 'N'),                ""),
        ("SV",      (1501.763,),                                     "stellar",   "absorption", None,       sns.color_palette("Set3", 14)[7],  ('N',),                    ""),
        ("SiII",    (1526.707,),                                     "ISM",       "absorption", None,       sns.color_palette("Set3", 14)[8],  ('N',),                    ""),
        ("FeII",    (1608.451,),                                     "ISM",       "absorption", None,       sns.color_palette("Set3", 14)[11], ('N',),                    "NIST ASD/Morton (2003) value; CHIANTI fe_2 gives 1608.536"),
        ("AlII",    (1670.7870,),                                    "ISM",       "absorption", None,       sns.color_palette("Set3", 14)[11], ('N',),                    ""),

        # Stellar (and interstellar) absorption lines of the optical and near-infrared, prominent in quiescent and
        # post-starburst galaxies (the Fraunhofer designations are given in the comments; the Balmer lines are listed
        # among the nebular lines above)

        ("CaII",    (3934.777, 3969.591),                            "stellar",   "absorption", None,       sns.color_palette("Set3", 14)[4],  ('N', 'N'),                "K and H lines (3p6.4s 2S - 3p6.4p 2P); also ISM absorption"),
        ("MgI",     (5168.761, 5174.125, 5185.048),                  "stellar",   "absorption", None,       sns.color_palette("Set3", 14)[4],  ('N', 'N', 'N'),           "b4, b2 and b1 lines (3s.3p 3P - 3s.4s 3S); NIST ASD"),
        ("NaI",     (5891.583, 5897.558),                            "stellar",   "absorption", None,       sns.color_palette("Set3", 14)[4],  ('N', 'N'),                "D2 and D1 lines (2p6.3s 2S - 2p6.3p 2P); NIST ASD; also ISM absorption"),
        ("CaII",    (8500.358, 8544.438, 8664.520),                  "stellar",   "absorption", None,       sns.color_palette("Set3", 14)[4],  ('N', 'N', 'N'),           "Near-infrared triplet (3p6.3d 2D - 3p6.4p 2P)"),

        # Broad stellar-wind emission of Wolf-Rayet stars (December 2026; not fitted so far): the "blue bump" around
        # 4600-4700 A (N III, N V and He II in WN stars; C III and C IV in WC stars) and the "red bump" around 5800 A
        # (C IV, with C III 5696 in WC stars). These lines come from the winds, not from photoionised gas, so the
        # Cloudy line census (Code/Cloudy/Line_census) cannot predict them (none reaches 1e-3 Hbeta there). The broad He
        # II 4686 of the blue bump is the nebular He II 4687 entry above, with a broad component. Blends: [Fe III] 4659
        # with C IV 4658, [Ar IV] 4713 and He I 4713 at the red edge of the blue bump, and [Fe VII] 5722 and He II 5694
        # next to C III 5696

        ("NIII",    (4512.145, 4512.228, 4516.119, 4519.410, 4524.823, 4532.128, 4535.848), "stellar", "emission", None, sns.color_palette("Set3", 14)[5], ('N', 'N', 'N', 'N', 'N', 'N', 'N'), "N III 4511-4535 (2s.2p.3s 4P - 2s.2p.3p 4D); WN stars"),
        ("NV",      (4605.027, 4621.264),                            "stellar",   "emission",   None,       sns.color_palette("Set3", 14)[5],  ('N', 'N'),                "N V 4604, 4620 (3s 2S - 3p 2P); early WN stars"),
        ("NIII",    (4635.424, 4641.943, 4643.149),                  "stellar",   "emission",   None,       sns.color_palette("Set3", 14)[5],  ('N', 'N', 'N'),           "N III 4634, 4640, 4642 (3p 2P - 3d 2D); WN stars, also Bowen fluorescence in AGN and X-ray binaries"),
        ("CIII",    (4648.720, 4651.552, 4652.786),                  "stellar",   "emission",   None,       sns.color_palette("Set3", 14)[6],  ('N', 'N', 'N'),           "C III 4647, 4650, 4651 (2s.3s 3S - 2s.3p 3P); WC stars"),
        ("CIV",     (4659.60,),                                      "stellar",   "emission",   None,       sns.color_palette("Set3", 14)[6],  ('N',),                    "C IV 4658 (n = 6 - 5, unresolved); NIST ASD observed wavelength (CHIANTI c_4 has only theoretical energies for n = 6, about 5 A off); WC stars"),
        ("CIII",    (5697.486,),                                     "stellar",   "emission",   None,       sns.color_palette("Set3", 14)[6],  ('N',),                    "C III 5696 (2s.3p 1P - 2s.3d 1D); WC stars (late WC in particular)"),
        ("CIV",     (5802.921, 5813.582),                            "stellar",   "emission",   None,       sns.color_palette("Set3", 14)[6],  ('N', 'N'),                "C IV 5801, 5812 (3s 2S - 3p 2P), the red bump; WC and WN stars"),

        # Far-infrared fine-structure coolant lines (numerical values in micron, equivalent to 10000 Angstrom)

        ("OIII",    (51.81454500e4,),                                "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[3],   ('Y',),                    "From NIST level energies (CHIANTI 10.0.2 value); CHIANTI 11.0.2 gives 51.8135"),
        ("NIII",    (57.33945000e4,),                                "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[1],   ('Y',),                    ""),
        ("OI",      (63.18516400e4,),                                "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[4],   ('Y',),                    ""),
        ("OIII",    (88.35639400e4,),                                "nebular",   "emission",   None,       sns.color_palette("Set1", 9)[0],   ('Y',),                    "From NIST level energies (CHIANTI 10.0.2 value); CHIANTI 11.0.2 gives 88.3392"),
        ("NII",     (121.8026800e4,),                                "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[5],   ('Y',),                    ""),
        ("OI",      (145.53498700e4,),                               "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[8],  ('Y',),                    ""),
        ("CII",     (157.73617000e4,),                               "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[2],   ('Y',),                    ""),
        ("NII",     (205.33880900e4,),                               "nebular",   "emission",   None,       sns.color_palette("Set2", 8)[1],   ('Y',),                    ""),
        ("CI",      (370.41152700e4,),                               "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[3],  ('Y',),                    ""),
        ("CI",      (609.12468800e4,),                               "nebular",   "emission",   None,       sns.color_palette("Set3", 14)[11], ('Y',),                    ""),

        # Far-infrared molecular lines (numerical values in micron, equivalent to 10000 Angstrom)

        ("CO10-9",  (260.2e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[9],  ('N',),                    ""),
        ("CO9-8",   (289.1e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[8],  ('N',),                    ""),
        ("CO8-7",   (325.2e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[7],  ('N',),                    ""),
        ("CO7-6",   (371.7e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[6],  ('N',),                    ""),
        ("CO6-5",   (433.6e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[5],  ('N',),                    ""),
        ("CO5-4",   (520.2e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[4],  ('N',),                    ""),
        ("CO4-3",   (650.3e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[3],  ('N',),                    ""),
        ("CO3-2",   (867e4,),                                        "molecular", "emission",   None,       sns.color_palette("Set3", 14)[2],  ('N',),                    ""),
        ("CO2-1",   (1300e4,),                                       "molecular", "emission",   None,       sns.color_palette("Set3", 14)[1],  ('N',),                    ""),
        ("CO1-0",   (2601e4,),                                       "molecular", "emission",   None,       sns.color_palette("Set3", 14)[0],  ('N',),                    ""),

        ("HCN10-9", (338.4e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[9],  ('N',),                    ""),
        ("HCN9-8",  (375.9e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[8],  ('N',),                    ""),
        ("HCN8-7",  (422.9e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[7],  ('N',),                    ""),
        ("HCN7-6",  (483.3e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[6],  ('N',),                    ""),
        ("HCN6-5",  (563.8e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[5],  ('N',),                    ""),
        ("HCN5-4",  (676.5e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[4],  ('N',),                    ""),
        ("HCN4-3",  (845.7e4,),                                      "molecular", "emission",   None,       sns.color_palette("Set3", 14)[3],  ('N',),                    ""),
        ("HCN3-2",  (1128e4,),                                       "molecular", "emission",   None,       sns.color_palette("Set3", 14)[2],  ('N',),                    ""),
        ("HCN2-1",  (1691e4,),                                       "molecular", "emission",   None,       sns.color_palette("Set3", 14)[1],  ('N',),                    ""),
        ("HCN1-0",  (3383e4,),                                       "molecular", "emission",   None,       sns.color_palette("Set3", 14)[0],  ('N',),                    ""),
        
        # Unknown/miscellaneous lines

        # 

]

# List of all lines (species/wl_A, e.g. ("CIII", 1908)) in library (use line(*args) for args in all_lines_lib to get all line objects),
# as well as a dictionary (with species as keyword) for all their properties
all_lines_lib = [(line_props[0], int(round(np.mean(line_props[1])))) for line_props in lines_lib]
lines_dict = {line_props[0]: [] for line_props in lines_lib}

for line_props in lines_lib:
    species, wls, origin, kind, alt_name, colour, forb_line, comment = line_props

    lines_dict[species].append((wls, origin, kind, alt_name, colour, forb_line, comment))

# Translation for emission/absorption strings
kind_dict = {"both": "emission/absorption"}

# Largest relative distance between the wavelength given to line() and the entry it resolves to before a warning:
# 0.3% up to 10 micron, and 1% beyond, where lines are conventionally referred to by their rounded wavelengths in
# micron (e.g. [O III] 88 for 88.356 micron)
wl_match_rtol = 3e-3
wl_match_rtol_FIR = 1e-2

class line:
    """

    Class for holding information about emission/absorption lines. Possible arguments:
    - species name as a string (e.g. "CIII" or "OII")
    - wavelength (e.g. 1908 or 3728), with units set by wl_unit
    - wl_unit (optional): wavelengths units, Angstrom or micron (default: Angstrom)
    - line_i (optional): specify a specific line in a multiplet (e.g. 0 will result in only the 1907 Å line out of the CIII λ 1907, 1909 Å doublet)

    Examples:
    >>> CIII = line("CIII", 1908)
    >>> CIII
    <C III UV nebular emission doublet object at 1908 Angstrom>
    >>> CIII.wls
    (1906.683, 1908.734)

    >>> line("CII", 158, wl_unit="micron")
    <[C II] FIR nebular emission singlet object at 158 micron>

    >>> line("CO", "1-0", atomic=False, wl_unit="micron")
    <CO 1-0 microwave molecular emission singlet object at 2601 micron>

    """

    def __init__(self, *args, wl_unit="Angstrom", atomic=True, line_i=None):
        self.atomic = atomic
        if self.atomic:
            if len(args) == 2:
                assert isinstance(args[0], str)
                assert isinstance(args[1], int) or isinstance(args[1], float)
                ion_idx = np.where([ch.isupper() for ch in args[0]])[0][1]
                element = args[0][:ion_idx]
                ionisation = args[0][ion_idx:]
                if wl_unit == "Angstrom":
                    wl_A = args[1]
                elif wl_unit == "micron":
                    wl_A = args[1] * 1e4
            elif len(args) == 0:
                element = "N/A"
                ionisation = "N/A"
                wl_A = None
            else:
                raise ValueError('arguments should consist of the species and wavelength e.g. line("CIII", 1908)')

            if isinstance(ionisation, int) or isinstance(ionisation, float):
                ionisation = int_to_roman(int(ionisation))
            
            self.element = element[0].upper() + element[1:]
            self.ionisation = ionisation.upper()
            self.molecule = None
            self.transition = None
            self.species = self.element + self.ionisation
        else:
            if len(args) == 2:
                assert isinstance(args[0], str)
                assert isinstance(args[1], str)
                molecule = args[0]
                transition = args[1]
                wl_A = None
            elif len(args) == 0:
                molecule = "N/A"
                transition = "N/A"
                wl_A = None
            else:
                raise ValueError('arguments should consist of the molecule and transition e.g. line("CO", "1-0")')
            
            # For molecular transitions, 'element' is the molecule (e.g. "CO") and 'ionisation' is the transition (e.g. "1-0")
            self.element = None
            self.ionisation = None
            self.molecule = molecule
            self.transition = transition
            self.species = self.molecule + self.transition

        # Specify wavelength unit of line: Angstrom or micron
        self.wl_unit = wl_unit

        # Specify a specific line in a multiplet
        self.line_i = line_i

        self.get_line_info(wl_A)

        self.name = self.species + ("{:d}".format(self.wl_nat) if self.wl_nat != -1 else "")
        self.names = [self.species + ("{:d}".format(int(round(wl))) if not np.isnan(wl) else "NaN") for wl in self.wls_nat]
        # Components whose wavelengths round to the same number get a letter in order of wavelength (e.g. the
        # fluorescent C II* 1335.66, 1335.71 as CII1336a, CII1336b), so that every component has a name of its own
        for name in set(self.names):
            if self.names.count(name) > 1:
                duplicates = [i for i, n in enumerate(self.names) if n == name]
                for letter, i in zip("abcdefgh", sorted(duplicates, key=lambda i: self.wls_nat[i])):
                    self.names[i] = name + letter
        
        self.set_labels()
    
    def set_line_i(self, line_i=None):
        # Specify a specific line in a multiplet (or reset by leaving line_i None)
        self.line_i = line_i
        self.wls = self.wls_orig

        self.get_line_info(np.mean(self.wls_orig))
        self.set_labels()

    def set_labels(self):
        # Label strings
        # r"$\mathrm{C \, III}$"
        alt_labels = {"Lya": (r"Ly$\mathrm{\alpha}$", r"Lyα", r"Ly \alpha"),
                        "Halpha": (r"H$\mathrm{\alpha}$", r"Hα", r"H \alpha"),
                        "Hbeta": (r"H$\mathrm{\beta}$", r"Hβ", r"H \beta"),
                        "Hgamma": (r"H$\mathrm{\gamma}$", r"Hγ", r"H \gamma"),
                        "Hdelta": (r"H$\mathrm{\delta}$", r"Hδ", r"H \delta"),
                        "Hepsilon": (r"H$\mathrm{\epsilon}$", r"Hε", r"H \epsilon"),
                        "H8": (r"H$8$", r"H8", r"H 8"),
                        "H9": (r"H$9$", r"H9", r"H 9"),
                        "H10": (r"H$10$", r"H10", r"H 10"),
                        "Paalpha": (r"Pa$\mathrm{\alpha}$", r"Paα", r"Pa \alpha"),
                        "Pabeta": (r"Pa$\mathrm{\beta}$", r"Paβ", r"Pa \beta"),
                        "Pagamma": (r"Pa$\mathrm{\gamma}$", r"Paγ", r"Pa \gamma"),
                        "Padelta": (r"Pa$\mathrm{\delta}$", r"Paδ", r"Pa \delta"),
                        "H11": (r"H$11$", r"H11", r"H 11"),
                        "H12": (r"H$12$", r"H12", r"H 12"),
                        "H13": (r"H$13$", r"H13", r"H 13"),
                        "Pa8": (r"Pa$8$", r"Pa8", r"Pa 8"),
                        "Pa9": (r"Pa$9$", r"Pa9", r"Pa 9"),
                        "Pa10": (r"Pa$10$", r"Pa10", r"Pa 10"),
                        "Pa11": (r"Pa$11$", r"Pa11", r"Pa 11"),
                        "Pa12": (r"Pa$12$", r"Pa12", r"Pa 12"),
                        "Brdelta": (r"Br$\mathrm{\delta}$", r"Brδ", r"Br \delta"),
                        "Br9": (r"Br$9$", r"Br9", r"Br 9"),
                        "Br10": (r"Br$10$", r"Br10", r"Br 10"),
                        "Br11": (r"Br$11$", r"Br11", r"Br 11"),
                        "OI+SiII": (r"$\mathrm{O \, I + Si \, II}$", r"O I + Si II", r"O \, I + Si \, II")}

        if self.atomic:
            particle = self.element
            descr = self.ionisation
        else:
            particle = self.molecule
            descr = self.transition

        if self.alt_name:
            self.flabel, self.stlabel, self.smlabel = alt_labels[self.alt_name]
            alt_str = "or {}, ".format(self.alt_name)
        else:
            # Fancy (LaTeX) label, simple text label, and simple label for use in \mathrm{}
            self.flabel = r"$\mathrm{{{} {} \, {} {}}}$".format(self.lpar, particle, descr, self.rpar)
            self.stlabel = r"{}{} {}{}".format(self.lpar, particle, descr, self.rpar)
            self.smlabel = r"{}{} \, {}{}".format(self.lpar, particle, descr, self.rpar)

            # Change alt_name to normal name if None
            self.alt_name = self.name
            alt_str = ""
        
        if self.wl_unit == "Angstrom":
            wl_val = self.wl
            wls_val = self.wls
            texsymb = r"\lambda \, "
            txtsymb = r"λ "
            texunit = r"\AA"
            txtunit = r"Å"
        elif self.wl_unit == "micron":
            wl_val = self.wl / 1e4
            wls_val = tuple(wl / 1e4 for wl in self.wls)
            texsymb = r""
            txtsymb = r""
            texunit = r"μm"
            txtunit = r"μm"
        
        if np.any(np.diff(np.round(self.wls_orig)) <= 1):
            wlf = ".1f"
        else:
            wlf = ".0f"

        # Quasi-extended label for all lines collectively, but only one (average) wavelength (fancy, simple text, and simple for use in \mathrm{})
        self.qflabel = self.flabel + r" ${}{:{wlf}} \, \mathrm{{ {} }}$".format(texsymb, wl_val, texunit, wlf=wlf)
        self.qstlabel = self.stlabel + r" {}{:{wlf}} {}".format(txtsymb, wl_val, txtunit, wlf=wlf)
        self.qsmlabel = self.smlabel + r"\, {}{}{:{wlf}} \, {}".format(txtsymb, r"\, " if txtsymb else r"", wl_val, texunit, wlf=wlf)
        
        # Extended label for all lines collectively (fancy, simple text, and simple for use in \mathrm{})
        self.eflabel = self.flabel + r" ${}".format(texsymb) + r", \, ".join(r"{:{wlf}}".format(wl, wlf=wlf) for wl in wls_val) + r" \, \mathrm{{ {} }}$".format(texunit)
        self.estlabel = self.stlabel + r" {}".format(txtsymb) + r", ".join(r"{:{wlf}}".format(wl, wlf=wlf) for wl in wls_val) + r" {}".format(txtunit)
        self.esmlabel = self.smlabel + r"\, {}{}".format(txtsymb, r"\, " if txtsymb else r"") + r", \, ".join(r"{:{wlf}}".format(wl, wlf=wlf) for wl in wls_val) + r" \, {}".format(texunit)
        
        # Extended labels for each line individually (fancy, simple text, and simple for use in \mathrm{})
        self.eflabels = [r"$\mathrm{{{} {} \, {} {}}}$".format("[" if self.forb_line[wli] == 'Y' else "",
                            particle, descr, "" if self.forb_line[wli] == 'N' else "]") + \
                            r"$\, {}{:{wlf}} \, \mathrm{{ {} }}$".format(texsymb, wl, texunit, wlf=wlf) for wli, wl in enumerate(wls_val)]
        self.estlabels = [r"{}{} {}{}".format("[" if self.forb_line[wli] == 'Y' else "",
                            particle, descr, "" if self.forb_line[wli] == 'N' else "]") + \
                            r" λ {:{wlf}} {}".format(wl, txtunit, wlf=wlf) for wli, wl in enumerate(wls_val)]
        self.esmlabels = [r"{}{} \, {}{}".format("[" if self.forb_line[wli] == 'Y' else "",
                            particle, descr, "" if self.forb_line[wli] == 'N' else "]") + \
                            r" \, λ \, {:{wlf}} \, {}".format(wl, texunit, wlf=wlf) for wli, wl in enumerate(wls_val)]

        self.name_str = self.lpar + particle + ' ' + descr + self.rpar + ' ' + \
                                ", ".join("{:.1f}".format(wl) for wl in wls_val) + " {}".format(txtunit) + \
                                " ({}{} {} {} line, {})".format(alt_str, self.wlr, self.origin, kind_dict.get(self.kind, self.kind), self.n_wls_str)
    
    def get_line_info(self, wl_A=None):
        # List of Species, Wavelength(s), Origin, Kind, Alternative names, Color, Forbidden line?
        species_list = lines_dict.get(self.species, [((np.nan,), "N/A", "N/A", None, "k", ('N',))])
        n_lines = len(species_list)
        
        if n_lines == 1:
            # Make sure there is only one line known for this species
            line_idx = 0
        elif n_lines > 1:
            if wl_A is None:
                raise SystemError("multiple lines for " + self.species + " known (at wavelengths of " + \
                                    ', '.join("{}".format(lines_wls) for lines_wls in [slist[0] for slist in species_list]) + " Angstroms)")

            # The entry closest to the given wavelength, through its mean wavelength or any of its components (a
            # multiplet spanning a wide range, such as [Fe II] 12570, 13209, 16440, can otherwise lose out to a single
            # line closer to its mean)
            line_dists = np.array([min(abs(np.mean(slist[0]) - wl_A), np.min(np.abs(np.asarray(slist[0]) - wl_A))) for slist in species_list])
            line_idx = np.argmin(line_dists)

        slist = species_list[line_idx]

        # Safeguard against a call that does not closely match the entry it resolves to (e.g. line("SiIII", 1908) for
        # Si III] 1883, 1892, presumably meant to be C III] 1908): warn if the requested wavelength is further than
        # wl_match_rtol (relative) from both the mean and every component of the entry
        entry_wls = np.asarray(slist[0], dtype=float)
        if wl_A is not None and np.isfinite(wl_A) and entry_wls.size and np.all(np.isfinite(entry_wls)):
            distance = min(abs(np.mean(entry_wls) - wl_A), np.min(np.abs(entry_wls - wl_A)))
            if self.line_i is not None:
                # A call may also give the mean of the components it selects (e.g. line("OIII", 4984, line_i=[1, 2]))
                distance = min(distance, abs(np.mean(np.atleast_1d(entry_wls[np.asarray(self.line_i)])) - wl_A))
            rtol = wl_match_rtol if wl_A < 1e5 else wl_match_rtol_FIR
            if distance > rtol * wl_A:
                warnings.warn("line({!r}, {:g}) resolves to the {} entry at {} Å, {:.1f} Å away (more than {:.1%})".format(
                              self.species, wl_A, self.species, ", ".join("{:g}".format(wl) for wl in entry_wls), distance, rtol), stacklevel=3)

        multiplicity_str = {1: "singlet", 2: "doublet", 3: "triplet"} #, 4: "quartet", 5: "quintet"

        # Wavelength properties
        self.wls = slist[0]
        self.wls_orig = self.wls
        
        if self.line_i is not None:
            self.wls = (self.wls[self.line_i],) if isinstance(self.line_i, int) else tuple(self.wls[line_i] for line_i in self.line_i)
        
        self.n_wls = len(self.wls)
        self.n_wls_str = multiplicity_str.get(self.n_wls, "multiplet")
        self.wl = np.mean(self.wls)
        self.wl_A = -1 if np.isnan(self.wl) else int(round(self.wl))

        # Frequency (in Hz: speed of light converted from m/s to Angstrom/s)
        self.nu = 299792458.0 * 1e10 / self.wl
        
        # Wavelength in alternative units
        if self.wl_unit == "Angstrom":
            self.wl_nat = self.wl_A
            self.wls_nat = self.wls
        elif self.wl_unit == "micron":
            self.wl_nat = -1 if np.isnan(self.wl) else int(round(self.wl/1e4))
            self.wls_nat = tuple(wl / 1e4 for wl in self.wls)

        # Wavelength range
        if self.wl >= 100.0 and self.wl < 4000.0:
            self.wlr = "UV"
        elif self.wl < 7500.0:
            self.wlr = "optical"
        elif self.wl < 2.5e4: # 25 000 Angstrom is 2.5 micron
            self.wlr = "NIR"
        elif self.wl < 10e4: # 10 micron
            self.wlr = "MIR"
        elif self.wl < 1e7: # 10 000 000 Angstrom is 1000 micron or 1 mm
            self.wlr = "FIR"
        elif self.wl < 1e9: # 1 000 000 000 Angstrom is 100 000 micron or 100 mm or 10 cm
            self.wlr = "microwave"
        elif self.wl >= 1e9:
            self.wlr = "radio"
        else:
            self.wlr = "N/A"

        # Other properties
        self.origin = slist[1]
        self.kind = slist[2]
        self.alt_name = slist[3]
        self.colour = slist[4]
        self.forb_line = np.array(slist[5])
        if self.line_i is not None:
            self.forb_line = np.array([self.forb_line[self.line_i]] if isinstance(self.line_i, int) else [self.forb_line[line_i] for line_i in self.line_i])

        if np.all(self.forb_line == 'Y'):
            self.lpar = "["
            self.rpar = "]"
        elif np.all(self.forb_line == 'N'):
            self.lpar = ""
            self.rpar = ""
        else:
            self.lpar = ""
            self.rpar = "]"

    def __repr__(self):
        if self.atomic:
            return "<{}{} {}{} {} {} {} {} object at {:d} {}>".format(self.lpar, self.element, self.ionisation, self.rpar,
                    self.wlr, self.origin, kind_dict.get(self.kind, self.kind), self.n_wls_str, self.wl_nat, self.wl_unit)
        else:
            return "<{}{} {}{} {} {} {} {} object at {:d} {}>".format(self.lpar, self.molecule, self.transition, self.rpar,
                    self.wlr, self.origin, kind_dict.get(self.kind, self.kind), self.n_wls_str, self.wl_nat, self.wl_unit)

    def __str__(self):
        return self.name_str

class line_list(line):

    def __init__(self, line_list):
        self.list = line_list
        if any([not isinstance(l, line) for l in self.list]):
            raise TypeError("one or more objects are not line objects")
        
        # Use the dictionary of a newly created line object, because self doesn't have line attributes yet
        for key in line().__dict__.keys():
            if key != "list":
                self.__dict__[key] = [l.__dict__[key] for l in self.list]



if __name__ == "__main__":
    ll = line_list([line(*args) for args in all_lines_lib])
    print("Lines in library (arguments and line info):\n", "Ion\tWavelength (Å)\tFrequency (GHz)\tInfo",
            *["{}\t{}\t\t{}\t\t{}".format(args[0], args[1], "{:.1f}".format(float(line(args[0], args[1]).nu/1e9)) if args[1] > 1e4 else "",
                                            line(args[0], args[1])) for args in all_lines_lib], sep="\n")
    print("\nLines in library (name and colour):\n", "Ion\tWavelength (Å)\tColour",
            *["{}\t{}\t\t#{:02x}{:02x}{:02x}".format(*args, *[int(c*255) for c in line(*args).colour]) for args in all_lines_lib], sep="\n")
    print("Examples of line objects:", line("CIII", 1908), line("OII", 3728), line("SiIII", 1887), line(), "", sep="\n")
