# TSMC28HPC+ 原生工艺适配

[English](tsmc28hpcp.md) | [中文说明](tsmc28hpcp_zh.md)

> **文档状态：持续维护的适配指南。** 当前范围是下文列出的 0.9 V core MOS
> wrapper 和分析链路，不代表完整 iPDK 支持。

`tsmc28hpcp` binding 在 circuitopt 内部直接求值用户本地已有许可的 TSMC
28HPC+ 模型。默认的 `tsmc28hpcp.nmos` / `tsmc28hpcp.pmos` 不会启动
ngspice：代码自行解析 HSPICE library 闭包、foundry MOS 宏和尺寸 bin，再由
项目内置的 Berkeley BSIM4.5 原生后端完成器件求值。

当前目标是 1d8 HSPICE deck 中的 0.9 V core `nch_mac` / `pch_mac`。foundry
文件只保存在本机，不提交到 Git；这避免误上传，但不会改变 license/NDA 约束。

## 模型入口

项目内标准可迁移入口是：

```text
PDK/tsmc28hpcp/models/hspice/cln28hpcp_1d8_elk_v1d0_2p2.l
```

当前 core MOS 适配只需要这个主模型文件，不需要复制完整 iPDK delivery。
`PDK/tsmc28hpcp/models/` 已被 Git 忽略。

外部安装可以使用：

```bash
export TSMC28_MODEL_DIR=/path/to/models/hspice
# 或
export TSMC28_PDK_ROOT=/path/to/iPDK_delivery
```

解析顺序为 `TSMC28_MODEL_DIR`、`TSMC28_PDK_ROOT`、项目内标准入口，最后是
`PDK_ROOT/tsmc28hpcp`。JSON 和 Python 源码中不记录任何电脑的绝对路径。

随代码提供的 Berkeley BSIM4.5 器件源码在构建期被编译进 `circuitopt_core`
扩展（由 `co-bsim4` Rust crate 驱动构建），而不是运行时首次使用才编译。安装
发布好的 `circuitopt-core` wheel 完全不需要编译器；从源码构建它则需要一次
Rust 工具链（rustup）和 C 编译器：`maturin develop --release -m
rust/crates/co-py/Cargo.toml`。正常仿真不需要 ngspice。

## JSON 绑定

```json
{
  "devices": [
    {"name": "MN", "drain": "OUT", "gate": "IN", "source": "GND", "W": 1.0, "L": 0.03},
    {"name": "MP", "drain": "OUT", "gate": "IN", "source": "VDD", "W": 2.0, "L": 0.03}
  ],
  "models": {
    "MN": {"pdk": "tsmc28hpcp", "model": "nmos",
           "section": "inherit", "bin": "auto"},
    "MP": {"pdk": "tsmc28hpcp", "model": "pmos",
           "section": "inherit", "bin": "auto", "vb": 0.9}
  },
  "bias": {"VDD": 0.9}
}
```

- `W`、`L` 单位为 µm。
- `NF` 原生传给 foundry macro，不在 wrapper 外重复缩放。
- PMOS bulk 通常显式设置为 core 电源 `vb=0.9`。
- 支持 `tt`、`ss`、`ff`、`sf`、`fs`；`nom` 是 `tt` 别名。
- `temperature` 单位为 K。
- 单管阈值失配通过 macro 的 `_delvto` 参数传入。

### 版图相关参数（`instance`）

`"layout": "macro"` 时用 macro 自带的默认值：`sa = saref`、`sb = sbref`，`spa`、`sap`、`spba` 等取参考值，
`sca = scb = scc = 0`，相当于没有 LOD 和版图相关偏移。TSMC N28 PDK 的 Virtuoso 原理图会把按版图算出的值
写进网表，例如 `nch_mac l=30n w=500n nf=1`：

```
sd=100n ad=3.75e-14 as=3.75e-14 pd=1.15u ps=1.15u nrd=0.662935 nrs=0.662935
sa=75.0n sb=75.0n sa1=75.0n ... spa=100n ... sap=91.9776n sapb=114.444n
spba=115.715n spba1=117.043n dfm_flag=0 spmt=1.11111e+15 ...
```

默认的 `"layout": "virtuoso"` 按 CDF 的规则为任意 W、L、`nf` 生成这些值。`"layout": "macro"` 保留
macro 默认值，模型报告对应这种情况。ngspice oracle 与原生后端使用同一套 `layout` 和 `instance`
设置：生成的数值会写到它的器件实例行（以及特征化网表）里，因此两个引擎描述的是同一个器件。Rust campaign 引擎会在每个候选尺寸上
重新生成这些值，所以尺寸扫描、工艺角和 Monte Carlo 用的都和标量路径相同。这套规则是从 TSMC N28 HPC+ 的原理图网表反推出来的：LDE 项的样本是核心和 ulvt 的
`nch_mac`/`pch_mac`，L = 30 nm，nf = 1 到 40；面积和周长的样本还包括 L = 1 µm、nf 最多 220 的管子：

- 第 i 根 finger 到扩散区边缘的距离是 `sa0 + i·(sd + L)`，其中 `sa0 = 75 nm`、`sd = 100 nm`。
- `sa`、`sa1`、`sa2`、`sa3`、`sa4` 各自取这样一个距离：macro 中该项应力核函数在这个距离上的值，
  等于各 finger 上核函数的平均值。对应的核函数是 `inv_sa`、`inv_sa1` …，以及 `sap` 里的
  `1/(s·scale + 1 nm)`。对 `sa` 来说这就是 BSIM4 的多 finger 平均；`sb_k = sa_k`。
- `spa`、`sap`、`spba`、`spba1` 由 macro 自己的表达式算出。CDF 写 `sapb` 时用的是
  `spbvar − spavar + 1 nm`，适配器照此复现。
- `spmt = spmb = 1e15/0.9`、`spomt = spomb = 0`、`spomt1`/`spomb1` 是 CDF 表示"附近没有金属"的取值。
- 面积和周长按完整的扩散区矩形计算：外侧 75 nm，内侧 100 nm。nf 为偶数时两侧外扩散区都归源端。

和 20 个网表实例对比，所有参数都吻合到网表的 6 位有效数字；与直接用网表值建的器件卡相比，漏极电流差 3e-7。
没有复现的部分：

- `nrd`/`nrs`：CDF 里叠加了一项接触电阻，现有样本定不下来，所以保留 macro 默认值。对 500 nm 单 finger NMOS，
  这会带来 0.6 %（0.45 V）到 1.2 %（0.9 V）的电流差；如果在意，可以用 `instance` 传入网表值。
- 这两份网表里有些大管完全没有 LDE 参数，只有 `sd`、面积和周长。这类管子用 `"layout": "macro"`，
  再加 `"instance": {"sd": "100n", ...}`。
- LDE 项只在 L = 30 nm 上有样本，其他长度依赖核函数本身对 L 的依赖关系。

也可以把网表值抄进绑定，精确复现单个实例：

```json
"MN": {"pdk": "tsmc28hpcp", "model": "nmos", "section": "inherit", "bin": "auto",
       "instance": {"sd": "100n", "sa": "75.0n", "sb": "75.0n", "spa": "100n",
                    "sap": "91.9776n", "...": "..."}}
```

- 取值可以是数字，也可以是 SPICE 数字字符串。
- 参数名必须是 macro 的参数，拼错会报错。`w`、`l`、`nf`、`multi` 仍用 `W`/`L`/`NF`/`mult` 设置。
- 上面这个实例在 Vgs = Vds = 0.45 V 下，代入网表值后电流降低 19 %（约相当于 Vgs 高 19 mV）。
- 这些值随 W 和 `nf` 变化，每种尺寸都要单独抄。
- 网表里没有 `sca`/`sodx`，所以 Spectre 对这两项用的也是 macro 默认值。

## 分析覆盖

原生路径支持：

- 非线性 DC 和完整四端工作点电流；
- AC/PAC 的四端电导与电荷线性化；
- Noise/PNoise 的四端相关白噪声和 flicker 噪声矩阵；
- 电荷守恒的 backward-Euler 与 Gear2 瞬态；
- 带解析四端 monodromy 的 PSS shooting；
- PAC 谐波转换与 PNoise 周期噪声折叠。

PNoise 会保留端口间相关性，并从模型中提取 flicker 指数，不再把所有器件都固定
假设为严格 `1/f`。

ngspice 只保留为独立 oracle。需要交叉核对时，显式使用
`tsmc28hpcp_ngspice.nmos` / `tsmc28hpcp_ngspice.pmos`，或调用
`circuitopt.oracle.ngspice_ac` 中的完整电路 helper。只有这条 oracle 路径需要
`NGSPICE_BIN`。

oracle 网表按 HSPICE 的定义重新声明了 `.func pwr(x,y)`，即 `sign(x)*|x|^y`。ngspice 内置的
参数 `pwr()` 会丢掉符号（即使开启 `ngbehavior=hsa` 也一样），而 `pch_mac` 有一个 LOD 应力项
（`steta002*pwr(kstress_vth002,1)`）的底数是负的。不加这个覆盖时，Virtuoso 版图的 PMOS 在
ngspice 里 `eta0` 偏高 12%，对 2 µm / 50 nm 的管子约为 4 mV 的直流偏移。加上之后，NMOS 和
PMOS 在 1 到 4 个 finger、两种 layout 下，原生后端与 ngspice 的差别都在 0.01 mV 以内。

当前代码负责电路仿真和优化，不负责 Cadence library 导入、版图、DRC/LVS、PEX、
可靠性检查或 tapeout sign-off；这些仍应使用官方 iPDK 与 foundry 认可的工具。

## 5T OTA 验证

验证电路严格只有五只 MOS，不含 ADC/CDAC：

```bash
python experiments/tsmc28_5t_ota_compare.py \
  --output /tmp/tsmc28_5t_compare.json
pytest -q tests/test_tsmc28_5t_ota.py
```

脚本用同一份 TSMC28 5T OTA 分别运行原生后端和显式 ngspice oracle，对比五只管子的
`Id/gm/gds`、差分 AC、1 kHz 到 10 GHz 输出积分噪声，以及 2 mV 差分输入阶跃
瞬态。报告内置固定验收阈值，并给出顶层 `passed` 标志。
