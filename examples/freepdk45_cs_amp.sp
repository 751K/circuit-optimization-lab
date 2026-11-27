* FreePDK45 single-ended CS amplifier with DC output servo, tt/27C
* Signal path : M1 (NMOS driver) -> VOUT, load = M2A (fixed mirror) || M2T (servo-controlled)
* Bias        : M3 diode + RB + MNB diode  (VBP for M2A, NB for OTA tail)
* Servo       : 5T OTA (MOA/MOB, MPA/MPB, tail MNT) compares VOUT with VREF (RT/RBOT divider),
*               integrates on CINT and drives VCTL (gate of M2T). fL ~ 11 kHz.
* Model cards: resolved relative to this file, i.e. <repo>/PDK/freepdk45
* (git-ignored; link the FreePDK45 delivery there, as for the other PDKs).
.include ../PDK/freepdk45/models_nom/NMOS_VTG.inc
.include ../PDK/freepdk45/models_nom/PMOS_VTG.inc
.options temp=27 tnom=27
.param fsig=1meg
VDD vdd 0 1.1
VIN vs 0 dc 0.33 ac 1 sin(0.33 5m {fsig})
RS  vs g 10
* signal path
M1   vout g    0   0   NMOS_VTG W=2.3u L=0.07u
M2A  vout vbp  vdd vdd PMOS_VTG W=1.6u L=0.15u
M2T  vout vctl vdd vdd PMOS_VTG W=1.6u L=0.15u
CL   vout 0 100f
* bias branch
M3   vbp vbp vdd vdd PMOS_VTG W=0.8u L=0.15u
RB   vbp nb 150k
MNB  nb  nb  0   0   NMOS_VTG W=2u   L=0.1u
* reference
RT   vdd  vref 390k
RBOT vref 0    700k
* servo OTA + integrator
MNT  t    nb   0   0   NMOS_VTG W=0.1u L=2u
MOA  pa   vout t   0   NMOS_VTG W=0.2u L=0.5u
MOB  vctl vref t   0   NMOS_VTG W=0.2u L=0.5u
MPA  pa   pa   vdd vdd PMOS_VTG W=0.2u L=0.5u
MPB  vctl pa   vdd vdd PMOS_VTG W=0.2u L=0.5u
CINT vctl vdd 10p
.control
op
print v(vout) v(vref) v(vbp) v(vctl) @m1[id] @mnt[id] i(VDD)
ac dec 50 1 10g
let mag = abs(v(vout))
let a0 = vecmax(mag)
let a0db = 20*log10(a0)
print a0db
let lim = a0/sqrt(2)
meas ac fL when mag=lim rise=1
meas ac f3db when mag=lim fall=1
tran 1n 5u
meas tran vmax max v(vout) from=2u to=5u
meas tran vmin min v(vout) from=2u to=5u
let vpp = vmax - vmin
print vpp
fourier 1meg v(vout)
.endc
.end
