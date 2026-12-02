# JSON 电路描述格式

[English](json_circuit_format.md) | [中文说明](README_zh.md) | [核心求解器概览](module_overview_zh.md)

> **文档状态：持续维护。** Loader 和 `schemas/circuit.schema.json` 是单一事实来源；
> 修改任一字段时必须同步更新本文。

## 目的

JSON 电路描述用于把电路拓扑、尺寸、偏置和分析元数据从 Python 源码中抽出来。这样换电路时优先修改 JSON，而不是修改 `circuitopt/analysis/ac_solver.py`、`circuitopt/analysis/noise_solver.py` 或 `circuitopt/analysis/transient_solver.py`。

当前 schema 文件位于：

```text
schemas/circuit.schema.json
```

当前示例文件位于：

```text
examples/single_stage.json
examples/resistor_load_stage.json
examples/afe_explore.json
examples/periodic_rc.json
```

## 最小结构

一个电路 JSON 至少需要：

```json
{
  "solved": ["OUT"],
  "rails": {
    "VDD": "VDD",
    "GND": 0.0,
    "IN": "VIN"
  },
  "devices": [
    {"name": "M1", "drain": "OUT", "gate": "IN", "source": "VDD", "W": 2000, "L": 80}
  ],
  "bias": {
    "VDD": 40.0,
    "VIN": 25.0
  },
  "outputs": ["OUT"]
}
```

其中：

- `solved` 是求解器要求解的未知节点。
- `rails` 是已知节点。值可以是数字常量，也可以是 `bias` 里的键。
- `devices` 是晶体管器件列表（当前为 PMOS_TFT；模型类型由 ``device_model`` 工厂决定，默认 ``"pmos_tft"``）。
- `bias` 给出 rail 引用的偏置电压。
- `outputs` 指定 AC/noise/transient 的输出观测节点。

## 字段说明

### `name`

可选。电路名称，仅用于显示和记录。

```json
"name": "single_stage_pmos_load"
```

### `solved`

必填。未知节点列表，顺序就是 MNA/DAE 求解向量的节点顺序。

```json
"solved": ["VOP", "VON", "VFBP", "VFBN", "NET20", "NET2"]
```

要求：

- 至少一个节点。
- 节点名不能重复。
- `outputs` 中的节点必须来自 `solved`。

### `rails`

必填。已知节点映射。

```json
"rails": {
  "VDD": "VDD",
  "GND": 0.0,
  "VB": "VB"
}
```

含义：

- `"GND": 0.0` 表示 GND 恒为 0 V。
- `"VDD": "VDD"` 表示节点 VDD 的电压从 `bias["VDD"]` 读取。
- 器件端口引用的节点必须在 `solved` 或 `rails` 中出现。

### `devices`

必填。每个 active device 都是三端晶体管（drain/gate/source）。模型实现由 ``device_model`` 工厂选择，默认为 ``"pmos_tft"``。

推荐对象写法：

```json
{
  "name": "M7",
  "drain": "VOP",
  "gate": "VCM",
  "source": "NET2",
  "W": 61365,
  "L": 61,
  "NF": 1
}
```

也支持简写数组：

```json
["M7", "VOP", "VCM", "NET2"]
```

如果使用数组写法，必须在 `sizes` 中提供 W/L。

### `sizes`

可选。器件尺寸映射，适合把 topology 和 sizing 分开。

```json
"sizes": {
  "M7": [61365, 61],
  "M8": [61365, 61]
}
```

规则：

- 如果 `devices` 对象里已经写了 `W` 和 `L`，可以不写 `sizes`。
- 如果两处都写，`sizes` 中的值会覆盖 `devices` 内嵌的 W/L。
- 所有器件最终都必须有 W/L。

### `nf`

可选。指定 finger 数。

全局写法：

```json
"nf": 2
```

逐器件写法：

```json
"nf": {
  "M7": 4,
  "M8": 4
}
```

也可以在 device 对象里写 `NF`。如果同时存在，顶层 `nf` 会覆盖同名器件的内嵌 `NF`。

### `models`

只要 `devices` 非空就必填。每个 MOS 都必须显式绑定 PDK、模型、工艺 section 和
几何 bin 策略；缺失或不完整会在解析阶段立即失败，不再回退到默认 PDK。

```json
"models": {
  "M1": {"pdk": "sky130", "model": "nmos",
         "section": "inherit", "bin": "auto", "extract_w": 24.0},
  "M3": {"pdk": "sky130", "model": "pmos",
         "section": "inherit", "bin": "auto", "vb": 1.8, "extract_w": 12.0}
}
```

- `pdk` 与 `model` 选择已注册的工艺和器件模型。
- `section` 可写固定卡片 section（如 `tt`/`ss`），或写 `inherit` 允许 PVT 扫描选择。
- `bin` 可写精确模型/bin 名，或写 `auto` 按几何唯一选 bin；精确值必须与解析结果一致。
- 旧 `type` 字段已废弃并会被拒绝。
- 其余键透传给器件构造函数。对 SKY130 器件：`vb`（衬底偏置，伏特；默认 0）、
  `extract_w`（µm——选择一个随包参考宽度参数卡，原生 BSIM 实例仍使用实际 `W`）、
  `temperature`（开尔文；默认 300.15）、`NF`（整数）。
- `bulk_rail` 可选，用于显式指出给 `vb` 供电的物理 rail；当多个 rail 具有相同直流
  电压时建议填写。未填写时，功耗统计会依次尝试 source 同名 rail 和常规
  `GND`/`VSS`/`VDD` 电源名。
- **FreePDK45**（`"freepdk45.nmos"` / `"freepdk45.pmos"`，另有低阈值型号
  `"freepdk45.nmos_vtl"` / `"freepdk45.pmos_vtl"` 绑定 `NMOS_VTL`/`PMOS_VTL` 卡——
  名义 vth0 0.322 V 对 0.4106 V，是共模贴近 VTG 阈值的比较器输入对的标准选择）
  直接解析平铺的
  BSIM4 level-54 模型卡，并使用进程内 Berkeley BSIM4.5 后端求值。模型卡声明
  `version=4.0`；该元数据字段不会在内置内核中切换另一套方程，原生单管与五管 OTA
  结果已用 ngspice 回归核对。器件键包括 `vb`（NMOS 为 0，PMOS 通常为 1.0V）、
  `corner`（`nom`/`tt`/`ss`/`ff`/`sf`/`fs`；默认 `nom`）、开尔文
  `temperature`、`NF`、`M` 以及内核支持的数值 BSIM4 实例参数。后端向 DC、AC、
  noise、transient、PSS、PAC、PNoise 提供完整端口电流、电导、电荷、电容和相关噪声。
  `extract_w` 仅作为旧配置兼容参数接受，原生器件始终使用实际几何尺寸。可选的
  `freepdk45_ngspice.nmos` / `.pmos` 保留旧缓存网格求值器，完整电路 ngspice helper
  则作为外部 oracle。模型卡位于 `PDK_ROOT/freepdk45/`；见
  `examples/freepdk45_fd_ota.json`（全差分 OTA 设计案例,[docs/freepdk45_fd_ota_design.md](freepdk45_fd_ota_design.md)）。
- **TSMC28HPC+**（`"tsmc28hpcp.nmos"` / `"tsmc28hpcp.pmos"`）绑定 licensed 1d8
  HSPICE deck 中的 0.9V `nch_mac` / `pch_mac` core wrapper。PMOS bulk 接 core 电源时使用
  `vb=0.9`。支持 `tt`/`ss`/`ff`/`sf`/`fs`（`nom` 是 `tt` 别名）、开尔文 `temperature`
  和原生传给 foundry macro 的 `NF`；`instance` 可以把网表里的版图相关 macro 参数（`sa`、`sd`、`spa` 等）
  原样传入。默认可迁移入口是
  `PDK/tsmc28hpcp/models/hspice/cln28hpcp_1d8_elk_v1d0_2p2.l`，可依次用
  `TSMC28_MODEL_DIR`、`TSMC28_PDK_ROOT` 覆盖。默认模型类型由内部 HSPICE 解析器和
  原生 Berkeley BSIM4.5 后端完成 DC、AC、noise、transient、PSS、PAC、PNoise，
  不启动 ngspice。需要回归交叉核对时，显式使用
  `tsmc28hpcp_ngspice.nmos` / `.pmos` oracle 别名。详见
  [TSMC28HPC+ 适配说明](tsmc28hpcp.md)。
- **TSMC65N**（`"tsmc65n.nmos"` / `"tsmc65n.pmos"`）绑定 licensed 65 nm
  low-power HSPICE deck 中的标准 `nch_mac` / `pch_mac` wrapper。支持
  `tt`/`ss`/`ff`/`sf`/`fs`（`nom` 是 `tt` 别名）。通过 `voltage`
  选择模型族（`"2.5V"` 或 `"3.3V"`）；PMOS bulk 接对应电源时使用 `vb=2.5`
  或 `vb=3.3`。默认搜索路径为
  `PDK/tsmc65n/models/online/<voltage>/hspice/`，可依次用
  `TSMC65_MODEL_DIR`、`TSMC65_PDK_ROOT` 覆盖。详见
  [TSMC65N 适配说明](tsmc65n_zh.md) 和 `examples/tsmc65n_inverter.json`。
- **GPDK045**（`"gpdk045.nmos"` / `"gpdk045.pmos"`，其他器件可写 `nmos1v`、`pmos1v_lvt`、
  `g45n1hvt` 这类名字）绑定 Cadence GPDK045 v6.0 Spectre 模型库。工艺角为
  `tt`/`ff`/`ss`/`fs`/`sf`（`nom` 是 `tt` 别名）和 `mc`；核心器件 1.1 V，PMOS bulk 接电源时
  用 `vb=1.1`。`layout` 为 `virtuoso`（默认，与 Virtuoso 原理图网表的扩散区几何一致）
  或 `wrapper`（模型库包装子电路自带的默认值）。默认搜索路径为 `PDK/gpdk045`，可依次用 `GPDK045_MODEL_DIR`、
  `GPDK045_PDK_ROOT` 覆盖。详见 [GPDK045 原生适配](gpdk045_zh.md)。
- 一个电路里部分器件是 OTFT、部分是硅是合法的——例如互补硅 OTA 独立绑定 NMOS/PMOS
  器件。见 `examples/sky130_5t_ota.json`。
- SKY130 正常仿真使用随包解析卡和原生 C BSIM4；FreePDK45、TSMC28HPC+ 与 TSMC65N 使用
  各自本地模型文件和同一原生后端。首次构建需要 C 编译器，ngspice
  仅用于 oracle 或生成新卡。缺少前置条件时会清晰报错。详见
  [PDK 支持矩阵](pdk_support_zh.md)。

### `bias`

可选但通常需要。提供 `rails` 中字符串引用的数值。

```json
"bias": {
  "VDD": 40.0,
  "VCM": 30.65,
  "VB": 9.84,
  "VC": 16.0
}
```

如果某个 rail 写成 `"VDD": "VDD"`，但 `bias` 里没有 `"VDD"`，求解时会失败。

### `adc`

可选。定义闭环 SAR 转换工作流；电路本体仍由普通 `devices`/`capacitors`/`vsources` 描述。
`bit_inputs`/`bit_inputs_bar` 是差分 CDAC 的 MSB→LSB PWL 源 key，比较器判决来自真实 transient 节点。

```json
"adc": {
  "type": "sar", "n_bits": 3, "vref": 1.0, "input_common_mode": 0.5,
  "bit_inputs": ["b2p", "b1p", "b0p"],
  "bit_inputs_bar": ["b2n", "b1n", "b0n"],
  "dummy_input": "bdp", "dummy_input_bar": "bdn",
  "sample_input": "sample", "sample_bar_input": "sample_b",
  "comparator_node": "vout", "comparator_threshold": 0.5,
  "sample_end": 1e-8, "bit_period": 2e-8, "edge_time": 2e-10
}
```

执行入口是 `circuit-opt adc`；`--vin` 做单次转换，`--sweep` 计算 DNL/INL，`--sine`
计算 SNDR/SFDR/ENOB。完整示例见 `examples/freepdk45_sar3.json`（静态 5T 比较器）与
`examples/freepdk45_sar6.json`（6-bit，静态三级比较器：两级二极管负载全差分前放
接 5T 镜像级；其名义斜坡是理想的 64 码阶梯）。

#### `adc.clock`

可选。为**时钟同步动态（StrongARM）比较器**生成选通波形。配置后
`sar_input_waveforms` 会生成名为 `input` 的波形 key：静息在 `low`（复位），在每个
bit 的 `decision_time` 附近脉冲到 `high`（评估）——锁存器在 CDAC 建立期间预充、判决
时刻再生。经 `transient_inputs` 用该 key 驱动时钟尾管/输出复位管的栅。省略该块即完全
复现静态比较器行为（不生成任何时钟波形，`examples/freepdk45_sar3.json` 渲染出的网表
逐字节不变）。

```json
"clock": {"input": "clk", "bar_input": "clkb", "high": 1.0, "low": 0.0,
          "eval_before": 3e-9, "reset_hold": 1e-9}
```

- `input`——必填，选通波形的 transient key。
- `bar_input`——可选，反相选通（`high + low - clock`）的 key；供复位管需要相反
  相位的锁存器使用（double-tail 第二级、PMOS 尾管锁存器）。
- `high` / `low`——评估/复位电平 [V]；默认 `high = adc.vref`、`low = 0`。
- `eval_before`——每个 `decision_time` 前多少秒拉高（默认 `0.3 * bit_period`）；必须
  小于 `bit_period/2 - edge_time`，保证被试 CDAC 电容切换完成后锁存器才采样。
- `reset_hold`——每个 `decision_time` 后多少秒复位（默认 `0.1 * bit_period`）。

#### `adc.mismatch`

可选。FreePDK45 SAR 的逐器件失配蒙特卡洛配置，由 `circuitopt.sar_mismatch_mc`
使用。所有 sigma 默认 `0.0`，因此省略该块（或全部置零）即复现标称转换。

```json
"mismatch": {
  "sigma_vth0": 5e-3, "w0": 1.0, "l0": 0.05,
  "sigma_cu": 0.01, "c_unit": 1e-14,
  "dnl_threshold": 0.5, "inl_threshold": 0.5
}
```

- `sigma_vth0`——晶体管阈值电压 sigma [V]，定义在参考面积 `w0*l0` 上；逐器件按
  `sigma_vth0 / sqrt(W*L / (w0*l0))`（Pelgrom 面积律）缩放，作为 BSIM4 实例参数
  `delvto` 注入。`sigma_vth0_nmos`/`sigma_vth0_pmos` 可分别覆盖 N/P 管。
- `sigma_cu`——CDAC 单位电容相对 sigma（定义在 `c_unit`）；容值 `C` 的电容相对 sigma 为
  `sigma_cu / sqrt(C / c_unit)`（二进制加权电容由多个单位电容并联，匹配更好）。
- `dnl_threshold` / `inl_threshold`——良率判定的 |DNL|/|INL| 上限，单位 LSB（默认 0.5）。
- `sweep_points`——可选的逐 trial 扫描子采样点数（默认全量 `2**n_bits` 码中心）。低于
  全密度时，跃变 DNL/INL 与 missing codes 无法测量（行内记为 NaN），良率改由
  `code_err_threshold` 判定——这是 12-bit 量级分辨率的筛查模式（全码 ramp 每 trial
  要 4096 次转换）。CLI 的 `--sweep-points` 可覆盖此值。
- `code_err_threshold`——子采样扫描的良率 |码误差| 上限，单位 LSB（默认 0.5，即每个
  被采样码中心必须读出自己的码）。

### `outputs`

可选但 AC/noise/transient 通常需要。支持单端或差分。

单端：

```json
"outputs": ["OUT"]
```

差分：

```json
"outputs": ["VOP", "VON"]
```

差分输出按第一个减第二个计算，即 `VOP - VON`。

### `input_drives`

可选。AC 分析中的小信号 gate drive，按器件名指定。

```json
"input_drives": {
  "M7": 0.5,
  "M8": -0.5
}
```

说明：

- 只对 gate 在 rail 上的器件有意义。
- 未列出的 gate 在 AC 中视为小信号地。
- 差分输入推荐使用 `+0.5/-0.5`，这样输入差分幅度为 1。

### `load_caps`

可选。固定电容列表，用于 AC/noise/transient stamping。

数组写法：

```json
"load_caps": [
  ["VOP", "GND", 5e-12],
  ["VON", "GND", 5e-12]
]
```

对象写法：

```json
"load_caps": [
  {"a": "OUT", "b": "GND", "C": 2e-12}
]
```

### `resistors`

可选。两端电阻列表，连接节点 `a`、`b`，阻值 `R`（欧姆，必须为正）。DC 走 KCL 支路电流 `(Va-Vb)/R`，AC/noise 按电导 `1/R` stamp，transient 按电导参与，并贡献热噪声 PSD `4kT/R`（计入 `dev_psd`，按电阻名索引）。

```json
"resistors": [
  {"name": "RL", "a": "OUT", "b": "GND", "R": 4e6}
]
```

数组写法：`["RL", "OUT", "GND", 4e6]`。

使用 PDK 时，条目可以不写 `R` 而写 cell 绑定——目前支持 GPDK045 的多晶和金属电阻
（`{"pdk": "gpdk045", "model": "resnsppoly", "w": 1, "l": 100, "body": "GND",
"section": "tt"}`）。loader 会把它展开成模型库里的 R/C 网络，内部节点命名为
`<name>.<node>`；`segments`（配合 `connection` 为 `series`/`parallel`）会像 Virtuoso pcell
那样把整个器件重复多份。`capacitors` 同样可以绑定 GPDK045 的 `mimcap`。详见
[GPDK045 原生适配](gpdk045_zh.md)。

### `capacitors`

可选。两端电容列表，连接节点 `a`、`b`，容值 `C`（法拉，必须为正）。DC 视为开路；AC 按导纳 `jωC` stamp；transient 用后向欧拉伴随模型。与 `load_caps` 等价，二者会合并处理；区别只是 `capacitors` 带名字、更适合通用 netlist。

```json
"capacitors": [
  {"name": "CL", "a": "OUT", "b": "GND", "C": 2e-12}
]
```

数组写法：`["CL", "OUT", "GND", 2e-12]`。

### `current_sources`

可选。理想直流电流源列表。电流 `I`（安培，可正可负）在源内部从 `nplus` 流向 `nminus`——即从 `nplus` 抽取 `I`、向 `nminus` 注入 `I`。DC 参与 KCL；在小信号 AC/noise 中视为开路（无贡献，亦无噪声）；transient 为恒定电流。

```json
"current_sources": [
  {"name": "IB", "nplus": "VDD", "nminus": "OUT", "I": 1e-6}
]
```

数组写法：`["IB", "VDD", "OUT", 1e-6]`。

### `vccs`

可选。压控电流源（VCCS）。输出电流 ``p → q``：``I = gm * (Vctrl_p - Vctrl_n)``。DC 进入 KCL；AC 中 stamp 进 G 矩阵；理想无噪声；transient 为瞬时电流，含完整 Jacobian 贡献。

```json
"vccs": [
  {"name": "G1", "p": "OUT", "q": "GND",
   "ctrl_p": "IN", "ctrl_n": "GND", "gm": 1e-4}
]
```

数组写法：`["G1", "OUT", "GND", "IN", "GND", 1e-4]`。

### `vsources`

可选。理想电压源，采用**真·MNA**求解：每个源新增一个支路电流未知量和一行约束
``V_p − V_q = value``，系统从 `n` 个节点扩到 `n_aug = n + m`。`value` 为常数 EMF（数字）
或瞬态输入波形 key（字符串，表示时变 ``E(t)``）。

```json
"vsources": [
  {"name": "V1", "p": "IN", "q": "GND", "value": 2.0}
]
```

数组写法：`["V1", "IN", "GND", 2.0]`。`p`、`q` 至少有一个是 solved 节点（两端皆 rail 的源会被拒绝）。

- **DC**：精确固定节点电压（节点仍在 solved 集合）；`ac_solve` 在 `branch_currents` 里附带报告支路电流（方向：源内部 `p → q`）。
- **AC / Noise**：DC 源视为短路（AC 地）；理想源无热噪声。源名出现在 `ac_drives` 中时作为 AC 激励。
- **Transient**：支持常数或波形 key 的 `E(t)`。编译 Rust 定网格内核直接处理扩展的
  `n_aug = n + m` 系统——含 vsource（或 VCVS/CCVS）支路电流未知量的电路仍报告
  `result["rust_grid_solver"] is True`。原生 BSIM adaptive Gear2 同样支持扩展系统；
  其 LTE 范数只控制动态节点电压，明确排除理想源的代数支路电流。通用 OTFT
  adaptive 路径仍要求 `n_aug == n`。生产路径不存在 Python 数值兜底；已废弃的
  `numba_grid_solver` 结果键已不存在（测试断言其不出现）。
- **PSS / PAC / PNoise** 同样支持：shooting monodromy 与 harmonic-balance 矩阵都用支路电流未知量做 bordered 扩展（PNoise 在有电压源时走 dense 路径）。

### `vcvs`

可选。压控电压源（VCVS）。输出电压 ``V_p − V_q = mu * (V_cp − V_cn)``。每个 VCVS 新增一个支路电流未知量（继承 ideal voltage source），约束行包含控制节点项。理想/无噪声。

```json
"vcvs": [
  {"name": "E1", "p": "OUT", "q": "GND",
   "cp": "INP", "cn": "INN", "mu": 100.0}
]
```

数组写法：`["E1", "OUT", "GND", "INP", "INN", 100.0]`。`p`、`q` 至少有一个是 solved 节点。

### `cccs`

可选。流控电流源（CCCS）。输出电流 ``I_out = beta * I_ctrl``，方向 ``p → q``。控制电流 ``I_ctrl`` 来自名为 `ctrl_name` 的电压源（vsource / VCVS / CCVS）的支路电流。理想/无噪声。不增加新支路电流——引用已有支路电流未知量。

```json
"cccs": [
  {"name": "F1", "p": "OUT", "q": "GND",
   "ctrl_name": "V1", "beta": 2.0}
]
```

数组写法：`["F1", "OUT", "GND", "V1", 2.0]`。`ctrl_name` 必须引用同拓扑中的 vsource、VCVS 或 CCVS。

### `ccvs`

可选。流控电压源（CCVS）。输出电压 ``V_p − V_q = gamma * I_ctrl``。控制电流 ``I_ctrl`` 来自名为 `ctrl_name` 的电压源的支路电流。每个 CCVS 新增一个支路电流未知量。理想/无噪声。

```json
"ccvs": [
  {"name": "H1", "p": "OUT", "q": "GND",
   "ctrl_name": "V1", "gamma": 100.0}
]
```

数组写法：`["H1", "OUT", "GND", "V1", 100.0]`。`p`、`q` 至少有一个是 solved 节点。`ctrl_name` 必须引用已有支路电流的源（vsource / VCVS / CCVS）。CCCS 和 CCVS 支持级联：CCCS 可控制 CCVS 的支路电流。

### `dc_guesses`

可选。DC 初值列表。每个对象只需要写部分或全部 solved 节点。

```json
"dc_guesses": [
  {"OUT": 20.0},
  {"OUT": 5.0},
  {"OUT": 35.0}
]
```

建议为容易多稳态或正反馈的电路提供几个物理合理初值。

### `aliases`

可选。给 DC operating point 增加别名，方便兼容旧代码或报告字段。

```json
"aliases": {
  "vfb": "VFBP",
  "net2": "NET2"
}
```

求解返回的 `dc_op` 会同时包含原始 solved 节点和 alias。

### `transient_inputs`

可选。把 transient 输入波形 key 连接到某些器件 gate。

```json
"transient_inputs": {
  "M7": "vip",
  "M8": "vin"
}
```

调用 transient 时传：

```python
tran = transient(sizes, bias, t, topo=topology,
                 inputs={"vip": vip_waveform, "vin": vin_waveform})
```

### `ac_drives`

可选。类似 `input_drives`，但驱动的是节点而不是器件 gate。适合输入先经过电阻、
电容或 testbench 前端网络，再到达有源器件的情况。

```json
"ac_drives": {
  "VINP": 0.5,
  "VINN": -0.5
}
```

### `periodic`

可选。给 PSS/PAC/PNoise 和周期 transient 使用的默认大信号周期激励。

```json
"periodic": {
  "frequency": 1000.0,
  "n_points": 101,
  "inputs": {
    "vin": {"type": "constant", "value": "VIN"},
    "clk": {"type": "pulse", "low": 0.0, "high": "VDD", "duty": 0.5,
            "rise": 20e-6, "fall": 20e-6}
  },
  "node_inputs": {"VIN": "vin", "CLK": "clk"},
  "current_inputs": [{"p": "VDD", "q": "OUT", "input": "iqinj"}]
}
```

支持的波形：

- 数字或 bias key：常量波形，例如 `"VIN"`。
- `constant` / `dc`：常量。
- `sine` / `sin` / `cosine` / `cos`：正弦/余弦，字段包括 `dc`、`amplitude`、`phase`、`frequency` 或 `harmonic`。
- `square`：理想方波，字段包括 `low`、`high`、`duty`、`delay`。
- `pulse`：有限边沿周期 pulse，额外支持 `rise`、`fall`。
- `pwl`：周期 PWL，字段为 `times` 和 `values`。

### `analyses`

可选。统一分析 dispatch 配置。调用 `circuitopt.analysis.analysis_dispatch.run_analysis_suite(spec)`
会按 `ac -> noise -> transient -> pss -> pac -> pnoise` 顺序运行已配置的分析；
PAC/PNoise 需要 PSS 时会自动复用或先运行 PSS。

`transient` / `pss` / `pac` / `pnoise` 的权威 option registry 位于
`circuitopt.analysis.analysis_options`。`analysis/analysis_dispatch.py` 从这个 registry 派生转发到
solver 的 kwargs 和默认值；JSON schema 也用测试和同一 registry 对齐，避免新增
solver 参数后 dispatch/schema/docs 继续漂移。
`analyses` 块中的未知选项会直接报错（例如把 `max_sideband` 拼成 `max_sidebands`
不会被静默忽略）。

```json
"analyses": {
  "pss": {
    "corner": "slow",
    "integration_method": "gear2",
    "adaptive": true,
    "tstab_periods": 10,
    "final_n_points": 3201,
    "residual_tol": 1e-12,
    "max_shooting_iters": 2,
    "jacobian_reuse": true,
    "analytic_jacobian": true
  },
  "pac": {
    "freqs": [100.0, 1000.0],
    "input_drive": {"vin": 1.0},
    "analytic": true,
    "max_sideband": 10,
    "n_period_samples": 384,
    "time_domain": false,
    "td_integration": "gear2",
    "td_n_period_samples": 768,
    "discrete": true,
    "lti_fast_path": true,
    "cache_linearization": true,
    "cache_forcing": true
  },
  "pnoise": {
    "freqs": [100.0, 1000.0],
    "input_drive": {"vin": 1.0},
    "max_sideband": 0,
    "n_period_samples": 32,
    "lti_fast_path": true,
    "cache_linearization": true,
    "band": [100.0, 1000.0]
  }
}
```

#### 频率网格与激励

| 键 | 适用分析 | 含义 |
| --- | --- | --- |
| `freqs` | `ac`、`noise`、`pac`、`pnoise` | 频点数组，或形如 `{"start": 1.0, "stop": 1e4, "num": 41, "scale": "log"}` 的对象。 |
| `input_drive` | `pac`、`pnoise` | 每个输入的小信号复幅值。复数可写成数字、`[real, imag]` 或 `{"real": ..., "imag": ...}`。 |
| `corner` | 全部 | `"typical"`、`"slow"`、`"fast"` 或显式模型偏移 map。 |

PAC 与 PNoise 复用 PSS 轨道，因此三者必须运行在同一 corner。`pss` 未写 corner 时，
dispatch 会继承唯一的 PAC/PNoise corner；依赖分析请求的 corner 与已构建的 PSS 不同时
直接报错，避免 typical/slow 混用。

#### 瞬态噪声

`transient` 块可以带一个 `noise` 对象。`noise` 分析用到的每个噪声源——MOS 沟道噪声
（热噪声 + 1/f）、BSIM4 compact model 的漏/栅/源相关端口噪声、以及每个电阻的 4kT/R——
都会按对应 PSD 生成高斯随机电流，注入到瞬态仿真中（与 Spectre 的 `tran noisefmax=`、
ngspice 的 `trnoise` 思路相同）。同一器件的相关端口一起生成，不同噪声源之间相互独立。

```json
"transient": {"tstop": 1e-6, "n_points": 11, "integration_method": "gear2",
              "noise": {"fmax": 5e10, "seed": 0}}
```

| 键 | 默认 | 含义 |
| --- | --- | --- |
| `fmax` | 必填 | 最高噪声频率 [Hz]。噪声每 `1/(2*fmax)` 采样一次，时间网格会细化到这个步长（用户给的时间点全部保留）。 |
| `fmin` | `1/(tstop - tstart)` | 最低噪声频率 [Hz]；低于它不生成噪声，用来限制 1/f 噪声的总功率。 |
| `seed` | 随机 | 随机种子。实际用到的 seed 会写进结果，任何一次运行都能复现。 |
| `scale` | `1.0` | 所有噪声 PSD 的倍数。设为 `0` 得到同一网格上的无噪声参考结果。 |
| `sources` | 全部 | 只让这些器件/电阻产生噪声，例如 `["M1"]`，用来逐器件拆分。 |
| `points_per_decade` | `40` | 先在对数频率网格上计算 PSD、再插值到 FFT 频点，这是该网格每十倍频的点数。 |
| `return_currents` | `false` | 同时返回注入的噪声电流波形。 |

结果中会多一个 `noise` 条目：seed、`dt`、`fmin`/`fmax`、噪声源列表、计算 PSD 所用的
直流工作点（`dc_op`），以及 `op_mismatch_V`——该工作点与瞬态自身起点之间的最大偏差。
计算这个工作点时，波形驱动的源固定在 t0 时刻的值；偏差超过 1 mV 会记入求解器诊断日志。

限制：

- PSD 固定在直流工作点上。对小信号工作（放大器在偏置点附近）这是准确的，与 ngspice
  `trnoise` 相同；但噪声不会像 Spectre 的偏置相关瞬态噪声那样随大信号调制。
  开关/周期平稳电路请用 `pnoise`。
- 需要固定时间网格（`adaptive: false`）；自适应步长会跳过噪声采样点。
- `fmax` 要远高于电路带宽：积分器会衰减接近 `fmax` 的噪声（对 RC，backward Euler
  给出 `kT/C * 2/(2 + dt/RC)`）。
- 用 Welch 估计谱时，只有比 `1/分段长度` 高几个频点以上的结果才可靠；更低频的 1/f
  功率会泄漏上来。

#### PSS

| 键 | 默认 | 含义 |
| --- | --- | --- |
| `analytic_jacobian` | `true` | 在收敛轨迹上一次采样 `G(t)`/`C(t)` 小信号矩阵构建 monodromy 矩阵。设为 `false` 回退到原路径，后者需要 `n_state` 次有限差分瞬态。 |
| `jacobian_reuse` | `true` | 用 Broyden 更新在 shooting 迭代间复用 Jacobian。疑难收敛或高精度对比时设为 `false`。 |
| `jacobian_rebuild_interval` | — | 每 N 次迭代重建一次 Jacobian（例如 `2`），而不是完全依赖 Broyden 更新。 |
| `final_n_points` | — | 确定性 final grid 的点数，见下文[可复现的 PAC/PNoise 转换](#可复现的-pacpnoise-转换)。 |

#### 自适应步长

适用于 gear2 瞬态与 PSS。设置 `"adaptive": true` 启用 LTE 控制的自适应步长，
dispatch 随后转发下列选项。pulse/square 周期输入会在自适应运行前补入边沿断点。

| 键 | 默认 | 含义 |
| --- | --- | --- |
| `adaptive_reltol` | 见 `analysis/adaptive_config.py` | 相对局部误差容差。 |
| `adaptive_vabstol` | 见 `analysis/adaptive_config.py` | 电压绝对误差容差。 |
| `adaptive_iabstol` | 见 `analysis/adaptive_config.py` | 电流绝对误差容差。 |
| `adaptive_max_steps` | 见 `analysis/adaptive_config.py` | 步数上限。 |
| `adaptive_h0` | — | 初始步长。 |

#### 原生 BSIM 瞬态

下列两个选项默认值均为 0，且都应通过与步长容差大幅收紧的参考解做 A/B 来选值，
而不是靠目测。

| 键 | 取值约束 | 含义 |
| --- | --- | --- |
| `bsim_model_bypass_tolerance` | `0 ≤ x ≤ newton_vtol`，单位 V | 取正值时启用紧凑模型的标准 device bypass，且仅在独占瞬态 Newton 环路内生效。设置前应先完成该电路的轨迹与 signoff A/B。 |
| `newton_error_fraction` | `0 ≤ x ≤ 1`，仅自适应可用（固定网格会拒绝） | 每个节点的 Newton 更新收敛到其自身步长误差预算 `adaptive_reltol*abs(V) + adaptive_vabstol` 的这一比例，而不再是对轨电位节点与零电位节点一视同仁的绝对 `newton_vtol`。因此零附近的节点被收得更紧，大电压节点在残余误差相对步长控制器已接受的误差可忽略时即停止。 |

#### 可复现的 PAC/PNoise 转换

同时设置 `final_n_points`、`"adaptive": true` 与至少一个 stabilization period。
自适应 gear2 此时只提供 warm start，其 accepted grid 不被冻结；dispatch 构造带相同
pulse/square 边沿断点的确定性 final grid。shooting、monodromy、profile 与最终返回的
轨迹都使用该网格。

#### PAC

| 键 | 默认 | 含义 |
| --- | --- | --- |
| `discrete` | `true` | 直接在引擎对 PSS 轨道的离散上求解（所走的步与积分行；不重采样、无边带截断）。支持任何驱动和 bordered 系统；`false` 选择下面的重采样路径。它也是 PNoise 的键：在那里选择同一算子的伴随，每个噪声源逐步求值。 |
| `analytic` | `true` | `discrete: false` 时：解析伴随谐波平衡：在轨道转换矩阵上每频点一次伴随线性求解，无额外瞬态运行。只有需要原有限差分 shooting 时才设为 `false`。 |
| `max_sideband` | — | 谐波平衡分辨率。 |
| `n_period_samples` | — | 谐波平衡分辨率。 |
| `time_domain` | `false` | 优先尝试加速的 time-domain Floquet 路径，面向 rail-driven chopper 类电路；不支持的拓扑在 `analytic` 为 `true` 时回退到谐波平衡。 |
| `td_integration` | — | time-domain 路径的 BDF 设置。 |
| `td_n_period_samples` | — | time-domain 路径的网格设置。 |

#### PAC/PNoise 缓存

| 键 | 默认 | 含义 |
| --- | --- | --- |
| `lti_fast_path` | `true` | 静态轨道 LTI 快速路径。 |
| `cache_linearization` | `true` | 复用挂在 PSS 结果上的线性化。 |
| `cache_forcing` | `true` | 复用挂在 PSS 结果上的激励项。 |

将其中任一项设为 `false` 可强制重新做有限差分或谐波平衡计算。缓存开启时，PNoise 会
复用 `pss_result` 上的采样 `G(t)`/`C(t)`、HB block 与相同频点的伴随解。

#### PNoise

| 键 | 默认 | 含义 |
| --- | --- | --- |
| `hb_solver` | `"auto"` | `"sparse"` 强制稀疏直接求解，`"iterative"` 强制 block-Jacobi 预条件 GMRES。`"auto"` 让小矩阵保持稠密，仅在 HB 矩阵足够大且非常稀疏时切换。 |
| `compute_condition` | `false` | PAC 边界矩阵的 condition 诊断。默认关闭，因为它每个频点都需要一次 SVD；`"profile": true` 或 `"debug": true` 同样会启用它。 |

JSON dispatch 的 `pnoise` 入口和 `pmos_chopper_pnoise(...)` 一样，默认使用精确离散伴随
（`discrete: true`），在转换边带上无截断。`discrete: false` 时走重采样 HB 路径，
`time_domain: true` 时走均匀网格 TD adjoint。

### `signoff`

可选。显式定义测量方法与验收边界。相位裕度、建立时间、积分噪声和饱和检查只允许从
这个块产生；系统不会再从任意 AC 响应、瞬态最后一个采样点、仿真噪声全频带或全部
MOS 自动猜测这些 signoff 指标。

```json
"ac_drives": {"Vinj": 1.0},
"signoff": {
  "measurements": {
    "phase_margin": {
      "analysis": "ac",
      "injection_source": "Vinj",
      "return_signal": {"RETURN_P": 1.0, "RETURN_N": -1.0},
      "polarity": -1,
      "return_scale": 0.5
    },
    "settling_time": {
      "analysis": "transient",
      "signal": {"OUTP": 1.0, "OUTN": -1.0},
      "target": 0.45,
      "start_time": 5e-9,
      "end_time": 10e-9,
      "tolerance": {"relative": 0.001, "reference": 0.9}
    },
    "noise": {
      "analysis": "noise",
      "band": [1e3, 50e6],
      "references": ["input", "output"]
    },
    "saturation": {
      "analysis": "ac",
      "devices": ["M1", "M2", "M3", "M4"],
      "minimum_headroom": 0.02
    }
  },
  "constraints": {
    "phase_margin": {"min": 60.0},
    "settling_time": {"max": 5e-9},
    "integrated_input_noise": {"max": 40e-6},
    "saturation": {"equals": true}
  }
}
```

PM 的 `injection_source` 必须是断在两个 solved 节点之间的恒定 0 V 源，并且是
`ac_drives` 中唯一非零的电压源；`return_signal` 是 solved 节点的显式加权和。
环路增益等于声明的返回信号除以断环源正端节点电压，再应用 `polarity` 和可选正数
`return_scale`。参考信号由物理断环位置固定，因此普通放大器传递函数不能冒充
环路增益。

建立时间必须固定目标和测量窗口。`tolerance` 可写成
`{"absolute": <V>}`，也可写成
`{"relative": <比例>, "reference": <V>}`；相对容差不会隐式使用目标值或末点值作为
参考。测量值是 `start_time` 之后首次进入容差带并一直保持到 `end_time` 的时间。

噪声 `band` 必须位于实际仿真频率范围内。饱和检查只检查列出的 MOS，并使用单位为
伏特的 `minimum_headroom`。瞬态饱和检查把 `analysis` 设为 `transient`，并显式声明
命名检查点，例如
`[{"name": "static", "time": 0.0}, {"name": "settled", "time": 5e-9}]`。
系统会在每个指定时刻插值全部 solved 节点，并用该 PVT 点精确绑定的 PDK MOS
重新计算工作区；不会复用初始 AC 工作点，也不会把最后一个采样点当作隐式检查点。
错误节点/器件、缺失分析、不支持的工作区以及不明确的环路注入都会产生
`signoff_configuration` invalid。

统一输出固定包含 `status`、`measurements`、`constraints`、`passed` 和
`worst_case`。未配置 `signoff` 时，`status` 为 `"not_configured"`、
`passed` 为 `null`；如果运行了 AC，仍会返回普通 gain、UGF 和真实源支路功耗。

多测试台 PVT 汇总见 [Signoff Campaign](signoff_campaign_zh.md)。campaign 使用独立
严格 schema：`schemas/signoff_campaign.schema.json`。

### `explore`

可选。设计空间探索配置——待扫描的变量及范围、可行性约束（gain/BW/IRN/power/area）、
优化目标。被 `circuitopt.campaign.explore`（采样→评估→约束→Pareto 选择）、`circuitopt.campaign.dataset`
（采样→评估每个候选、不过滤——产出带标签的训练集）、`circuitopt.campaign.optimize`（用训练好的
surrogate 筛选→校验入围候选）三处消费。

```json
"explore": {
  "variables": {
    "in_pair_W": {"min": 40000, "max": 90000, "targets": ["M7.W", "M8.W"]},
    "VCM":       {"min": 28.0,  "max": 33.0}
  },
  "constraints": {"gain_dB": {"min": 20}, "bw_Hz": {"min": 100},
                  "irn_uV": {"max": 44.5}},
  "objectives":  {"area": "min", "power_uW": "min"},
  "band":  [0.05, 100.0],
  "freqs": {"start": -2, "stop": 3, "num": 81}
}
```

- `variables` ——每项需要数值 `min`/`max`。`targets` 让一个变量同时驱动多个 key
  （匹配/对称器件对）；默认为 `[<变量名>]`。`round`（小数位）把采样值吸附到网格；
  `int` 取整（对 W/L/NF 很有用）。
- `constraints` ——每个指标需要 `min` 和/或 `max` 边界。已知指标：`gain_dB`、
  `gain_peak_dB`、`bw_Hz`、`irn_uV`、`power_uW`、`area`。
- `objectives` ——`{指标: "min" | "max"}`；至少要有一个。
- `band` ——`[f_lo, f_hi]`（Hz），用于频带积分的 `irn_uV` 指标。
- `freqs` ——AC/noise 分析网格：`{"start": <log10 Hz>, "stop": <log10 Hz>,
  "num": <点数>}`（对数间隔）。

**target 语法**——除了 `"DEV.W"` / `"DEV.L"` / `"DEV.NF"`（器件尺寸）和裸 bias key，
`targets` 还支持结构化设计轴（每个都会逐候选重建电路；由 `circuitopt.campaign.dataset`/
`circuitopt.campaign.optimize` 消费，`circuitopt.campaign.explore` 不支持）：

| Target | 轴 | 说明 |
|--------|------|-------|
| `"<CapName>.C"` | 具名电容的容值（F） | 对应 `capacitors` 条目需要带 `"name"` |
| `"<ResName>.R"` | 具名电阻的阻值（Ω） | 对应 `resistors` 条目需要带 `"name"` |
| `"periodic.frequency"` | 周期激励的时钟频率 | 需要 `periodic` 块 |
| `"pvt0"` / `"pbeta0"` | 连续全局工艺偏移 | 路由进 `evaluate(corner=...)`；采样它就把离散 corner 扫描变成连续 PVT 训练数据 |

上面 `models` 字段为每个 MOS 显式绑定 PDK、模型、section 和几何 bin 策略（例如扫描
一个 SKY130 器件的 `W`）；`explore` 块本身不用变——`models` 和
`explore.variables` 可以自由组合。

## 完整示例

见：

```text
examples/single_stage.json        # 单管共源级（PMOS_TFT）
examples/resistor_load_stage.json # PMOS + 电阻负载 + 输出电容 + 电流源
examples/voltage_divider.json     # 理想电压源（真·MNA）— 电阻分压器
examples/vcvs_amplifier.json      # VCVS 放大器 — 线性增益 100×
examples/sc_lpf.json              # 开关电容低通（两相，PMOS 开关 + vsource 时钟）
examples/afe_explore.json         # 10 管 AFE 含 explore 配置
examples/periodic_rc.json         # 纯 RC 周期 PSS/PAC/PNoise dispatch
examples/sky130_5t_ota.json       # 硅 SKY130 互补 5T OTA —— `models` 块 + explore/dataset/optimize
examples/freepdk45_sar3.json      # FreePDK45 全差分 3-bit SAR ADC —— 全电荷 .tran + DNL/INL/ENOB
```

可以这样加载并运行：

```python
import numpy as np

from circuitopt.circuit.circuit_loader import load_circuit_json
from circuitopt.analysis.ac_solver import ac_solve
from circuitopt.analysis.noise_solver import noise_analysis
from circuitopt.analysis.transient_solver import transient

spec = load_circuit_json("examples/single_stage.json")
freqs = np.logspace(0, 4, 121)

ac = ac_solve(spec.sizes, spec.bias, freqs, topo=spec.topology, nf=spec.nf)
noise = noise_analysis(spec.sizes, spec.bias, freqs, topo=spec.topology, nf=spec.nf)

t = np.linspace(0, 1e-3, 100)
vin = np.full_like(t, spec.bias["VIN"])
tran = transient(spec.sizes, spec.bias, t, topo=spec.topology,
                 nf=spec.nf, inputs={"vin": vin})
```

或直接运行 JSON 内配置的分析：

```python
from circuitopt.analysis.analysis_dispatch import run_analysis_suite
from circuitopt.circuit.circuit_loader import load_circuit_json

spec = load_circuit_json("examples/periodic_rc.json")
results = run_analysis_suite(spec)
pac_gain = results["pac"]["gains"]
pnoise_irn = results["pnoise"]["irn_uV_band"]
```

## 当前限制

当前 JSON 格式仍是本地求解器的电路描述，不是完整 SPICE netlist。

已支持：

- 三端晶体管器件（PMOS_TFT，通过 ``TransistorModel`` 接口）。
- 电阻、电容、理想直流电流源、VCCS（压控电流源）、VCVS（压控电压源）、CCCS（流控电流源）、CCVS（流控电压源）、理想电压源（真·MNA）。
- DC/AC/noise/transient 共享拓扑（电阻含热噪声；受控源与理想电压源为理想/无噪声）。
- 单端或差分输出。
- 固定 load capacitance。
- AC gate drive 和 node drive。
- transient gate waveform 和 node waveform。
- 从 JSON dispatch 周期 PSS/PAC/PNoise。
- DC 初值。
- 器件模型抽象（``circuitopt/circuit/device_model.py``）——支持新增模型类型而不改求解器代码。
- NMOS 和 PMOS 覆盖 AT4000TG OTFT（仅 PMOS）以及 SKY130、FreePDK45、
  TSMC28HPC+ 三套硅 PDK。
- 通过 `models` 字段做逐器件模型绑定——混合 OTFT/硅电路；每个 MOS 都必须显式给出
  PDK、模型、section 和 bin，缺失或不完整会立即报错。
- 硅 DC/AC/noise/transient；SKY130、FreePDK45 与 TSMC28HPC+ 均走项目内部
  原生 BSIM4 后端。

尚未支持：

- ADC transient noise、版图寄生提取和晶体管级 SAR 数字状态机。
- 多输出同时分析。
- 层次化子电路。
- 任意用户电路 SPICE 网表导入。项目内部 HSPICE 解析器当前只用于受支持的本地模型库展开。

电路描述能力的扩展通过 ``circuitopt/circuit/device_model.py``（器件模型注册表）和 ``circuitopt/analysis/ac_mna.py``（MNA 电压源 / VCCS / VCVS / CCCS / CCVS stamp 原语）实现。
