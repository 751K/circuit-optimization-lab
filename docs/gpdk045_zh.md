# GPDK045 原生适配

[English](gpdk045.md) | [中文说明](gpdk045_zh.md)

`gpdk045` 绑定在 CircuitOpt 内部求值 Cadence Generic PDK 45 nm（GPDK045 v6.0）的
Spectre MOS 模型库，不调用 Spectre 或 ngspice：CircuitOpt 解析 `gpdk045_mos.scs`，
求值工艺角 section、器件包装子电路的参数和按几何尺寸选中的分箱，再把得到的 BSIM4
模型卡交给内置的原生紧凑模型后端。

GPDK045 随 Cadence 软件授权分发。模型文件放在 Git 之外，适配器只读取它。

## 本地模型文件

`gpdk045_mos.scs` 所在目录的查找顺序：

1. `GPDK045_MODEL_DIR`
2. `GPDK045_PDK_ROOT`（交付包根目录、其中的 `models/spectre`，或包含交付包的目录）
3. 项目内 `PDK/gpdk045`（已被 Git 忽略；可以是指向交付包的符号链接）
4. `PDK_ROOT/gpdk045`

```bash
ln -s /path/to/gpdk045_v_6_0 PDK/gpdk045
```

## JSON 绑定

```json
{
  "models": {
    "M1": {"pdk": "gpdk045", "model": "nmos1v",
           "section": "tt", "bin": "auto"},
    "M2": {"pdk": "gpdk045", "model": "pmos1v",
           "section": "tt", "bin": "auto", "vb": 1.1}
  }
}
```

尺寸单位为微米（画图尺寸 `W`、`L`；`NF` 为 finger 数）。核心器件工作电压 1.1 V。
工艺角为 `tt`、`ff`、`ss`、`fs`、`sf`（`nom` 等同 `tt`），统计仿真用 `mc`；
`"section": "inherit"` 时由 `--corner` 选择。温度用 `temperature` 键，单位开尔文
（默认 300.15 K）。

### 实例几何（`layout`）

模型库包装子电路的默认值是 `sa = sb = 0.61 µm`，正好等于模型卡的 `saref`，因此没有扩散区长度
（LOD）应力。Virtuoso 原理图不用这组默认值：`nmos1v`/`pmos1v` 的 CDF 会把自己的
`sa sb sd as ad ps pd nrs nrd` 写进网表。`layout` 决定适配器用哪一组：

| `layout` | `sa = sb` / `sd` | 用途 |
| --- | --- | --- |
| `virtuoso`（默认） | 140 / 160 nm（1.8 V 器件为 150 / 180 nm） | 与 Virtuoso/Spectre 仿真对齐 |
| `wrapper` | 610 / 80 nm（模型库默认值） | 对照模型报告的目标值 |

`virtuoso` 下单 finger 时 `as = w·sa`、`ps = 2·(w+sa)`，与参考手册 datasheet 一致。多 finger 时
内侧扩散区长度为 `sd`；finger 数为偶数时两侧外扩散区都归源端。
窄管受应力影响明显。与 Virtuoso 原理图上的 Spectre 结果对比（tt，27 °C）：

| 测量项 | Spectre | `virtuoso` | `wrapper` |
| --- | --- | --- | --- |
| 0.25/0.22 µm NMOS 二极管在 1.148 µA 下的 Vgs | 0.467 V | 0.467 V | 0.448 V |
| 6 finger 管在 Vds = 0.7 V 下的电流比 | 9.13 | 9.17 | 7.34 |

`instance` 可以在任一 `layout` 之上覆盖单个包装参数，比如从网表抄来的值：`"instance": {"sa": "200n", "sb": "200n"}`。
参数名必须是包装子电路的参数；`w`、`l`、`nf`、`multi` 仍在绑定里设置。

只有 `wrapper` 能复现模型报告里的 Idsat 目标值；用 `virtuoso` 时同样的器件偏差 −22 % 到 +7 %。
可见模型报告是在没有 LOD 应力的条件下提取的。

### 器件名

`model` 可以写简称、Virtuoso 库里的 cell 名或 Spectre 包装子电路名，三者指向同一器件：

| 简称 | Virtuoso cell | Spectre 子电路 | 器件 |
| --- | --- | --- | --- |
| `nmos` / `pmos` | `nmos1v` / `pmos1v` | `g45n1svt` / `g45p1svt` | 1.1 V 标准 Vt |
| `nmos_hvt` / `pmos_hvt` | `nmos1v_hvt` / `pmos1v_hvt` | `g45n1hvt` / `g45p1hvt` | 1.1 V 高 Vt |
| `nmos_lvt` / `pmos_lvt` | `nmos1v_lvt` / `pmos1v_lvt` | `g45n1lvt` / `g45p1lvt` | 1.1 V 低 Vt |
| `nmos_na` | `nmos1v_nat` | `g45n1nvt` | 1.1 V native NMOS |
| `nmos_18` / `pmos_18` | `nmos2v` / `pmos2v` | `g45n2svt` / `g45p2svt` | 1.8 V 厚栅氧 |
| `nmos_na18` | `nmos2v_nat` | `g45n2nvt` | 1.8 V native NMOS |

尺寸超出某个器件的分箱范围时报 `selects 0 bins`，不会退回到别的分箱。

## 统计模型（Python API）

模型库里的统计量通过器件构造函数（`Gpdk045NativeNfet` / `Gpdk045NativePfet`）暴露，随机数由调用方抽取。

- `mismatch=(z1, z2)`：包装子电路里叫 `misa1`/`misa2` 的两个逐器件标准正态随机量。
  子电路按 `1/sqrt(m*nf*L*W)`（Pelgrom）把它们换算成 Vth、L、W、tox 的偏移。对标准
  Vt NMOS，1 µm² 器件上 `misa1` 取 1 时 Vth 偏移约 0.43 mV（0.001364 × 0.314 V）。
- `process={"random1": ..., "random24": ...}`，配合 `corner="mc"`：`mc*` section 把这些
  全局工艺随机量折算进工艺角偏移。同一个 Monte Carlo 样本里的所有器件必须传入相同的 `process`。

```python
from circuitopt.pdk.gpdk045 import Gpdk045NativeNfet

dev = Gpdk045NativeNfet(2.0, 0.1, corner="mc",          # W、L 单位 µm；模型 nmos1v
                        process={"random1": 0.8}, mismatch=(-1.2, 0.4))
dev.model_card, dev.instance_card   # 原生后端求值用的 BSIM4 卡片
dev.bin_name, dev.card_path         # 选中的分箱和来源模型库
```

## 电阻与 MIM 电容

`resistors`、`capacitors` 里的条目可以写 GPDK045 的 cell 名而不写数值，加载时由 loader
展开成模型库里定义的 R/C 网络：

```json
"resistors": [
  {"name": "RB", "a": "VBP", "b": "GND", "pdk": "gpdk045", "model": "resnsppoly",
   "w": 1.0, "l": 100.0, "body": "GND", "section": "tt"}
],
"capacitors": [
  {"name": "CC", "a": "OUT", "b": "GND", "pdk": "gpdk045", "model": "mimcap",
   "w": 10.0, "l": 10.0, "body": "GND", "section": "tt"}
]
```

- `model` 是 Virtuoso cell 名：`resnsppoly`、`resnsnpoly`、`ressppoly`、`ressnpoly`
  （以及对应的两端口 `_2` cell）、`resm1` … `resm11`、`mimcap`。三端器件需要 `body`。
  `w`/`l` 单位微米；`mult` 表示并联份数；`temperature` 单位开尔文（默认 300.15）。
- 电阻还可以写 `segments` 和 `connection`（`series`，默认；或 `parallel`），对应 Virtuoso CDF 的
  Segments 和 Segment Connection。和 Virtuoso pcell 一样，每一段都是一个带自己端头电阻的完整器件：
  `"l": 100, "segments": 7` 表示 7 个 100 µm 电阻串联，连接点为 `<name>.j1` … `<name>.j6`，
  各段的内部节点在 `<name>.s1.` … 之下。一整根 `l = 700` 的电阻只有一对端头（分段时是 7 对），
  对 0.4 µm 宽的 `resnsppoly` 来说阻值约低 0.2 %（一对端头约 433 Ω）。
- 高阻多晶电阻（`resnsppoly`）展开为两个接触电阻、四段主体电阻和五个对 `body` 的电容；
  MIM 电容展开为主电容、两个串联电阻和对 `body` 的下极板电容。内部节点命名为
  `<name>.<node>`，自动加入 `solved`，并在 `dc_guesses` 里用两端电压的中点作为初值。
- `section` 必须显式写出（`tt`、`ff`、`ss`、`fs`、`sf`、`mc`）：无源器件只在加载时展开一次，
  所以不接受 `inherit`；`run --corner X` 时如果某个无源器件的 section 不是 `X` 会直接报错。
  与 `gpdk045.scs` 一致，`fs`、`sf` 工艺角使用慢速的无源器件 section。
- `spec.passives` 给出每个器件的子电路名、端到端电阻和寄生电容。
- Python API `circuitopt.pdk.gpdk045.expand_passive(model, name, terminals,
  width_um=..., length_um=..., ...)` 给出同样的展开结果，还接受 `process`（配合 `corner="mc"`）
  和 `mismatch`（MIM 电容的 `mimfactor_b_mis`）。

扩散电阻和 n 阱电阻（`ressndiff`、`resnwsti` 等）内含随偏置变化的对 body 结二极管，
暂不支持；绑定时会报错并说明原因。

## 验证

- Idsat（Vgs = Vds = 1.1 V，25 °C）与 `gpdk045_PDK_Model_Report.pdf`（表 2.5、2.7）中的
  目标值在五个工艺角、四个报告尺寸、NMOS 和 PMOS 上都吻合，偏差 +0.2 % 到 +1.4 %（`layout="wrapper"`）。
- 恒流 Vth（Icon = 1e-8 A × W/L，Vds = 0.05 V）在 0.12/0.04、10/0.04、0.12/10 µm
  三个尺寸上误差小于 5 mV。10/10 µm 处报告值对应的是模型自身输出的 `vth`
  （0.359 V 对 0.36 V），而不是恒流法读数，说明报告在这个尺寸上的提取口径不一致。
- 同一批平铺模型卡放进 ngspice 的 BSIM4，共源放大器的工作点、增益和 −3 dB 带宽一致
  （见 `tests/test_gpdk045.py`），1 MHz 瞬态差别在 10 µV 以内。

- 与 Virtuoso 原理图上的 Spectre 结果对比：`layout="virtuoso"` 下，窄 NMOS 二极管和 6 finger
  镜像管的误差在 1 mV 和 0.5 % 以内（见上表和 `tests/test_gpdk045.py`）。

目前与 Spectre 的对比只有一种尺寸、一个偏置点。依赖二阶效应之前，应先做更大范围的扫描对比。

## 丢弃的 Spectre 专有参数

`minr`、`mbewl`、`mvtwl`、`mismatchmod` 不在 Berkeley BSIM4 参数表里，会被丢弃。这不影响
结果：所有模型卡都设置 `mismatchmod=0`，关闭了 Spectre 内建失配模型，`mbewl`/`mvtwl`
只在该模型里使用；`minr` 只是数值下限。遇到 `mismatchmod` 非零的卡时适配器会报错。

## 已知近似

- 模型卡声明 BSIM4 `version=4.3`，用内置的 BSIM4.5 方程求值。模型卡还设置了 `wpemod=1`，
  但阱邻近效应（WPE）是 BSIM4.5 才引入的，所以适配器强制 `wpemod=0`。这与 Spectre 一致：
  上面的对比在不含 WPE 时吻合到 1 mV；而用 4.5 方程时，CDF 给出的 `sca`/`scb`/`scc` 会让 Vth 偏移几百 mV。
- 多 finger 的面积和周长按参考手册的文字描述计算。CDF 回调是编译后发布的，看不到代码。
  这几个量只影响结电容。
- 没有建模包装子电路里的多晶栅电阻（`xrg`，约 15 Ω/方），因此缺少它的热噪声以及它与
  栅电容构成的 RC。1 µm × 45 nm 器件上约 110 Ω。
- 无源器件按零偏置求值：去掉了电阻的电压系数（`v(a,b)` 项）。对多晶电阻，这一项对 R 的
  影响小于 0.2 %。MIM 电容里几 pH 的串联电感按短路处理。
- 模型库 `mc` section 把多晶电阻的宽度偏差写成 `dxw × 随机量`，所以 Monte Carlo 的名义值
  （随机量全为 0）比 `tt` 低约 3 %（`resnsppoly`）。适配器照原样复现，不做修正。
- 二极管、双极管、变容管、电感以及扩散/n 阱电阻没有绑定。
- `circuitopt.spice.spectre_import`（网表导入）目前仍只绑定 TSMC65N 器件。
