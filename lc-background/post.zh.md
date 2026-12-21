<div class="bc" markdown="0">
<p class="bc-lead">本章收录<a href="/notes/logic-chain/zh/">第 0 章</a>的主线图和后面 7 章用到的硬件、模型与术语。主线<a href="/notes/logic-chain/zh/#costs">三张卡片</a>中，80 GB、BF16 989 TFLOP/s、HBM 3.35 TB/s 和 NVLink 单向 450 GB/s 是 H100 SXM 的规格<sup class="cite">[<a href="#ref-1">1</a>]</sup>，跨节点 50 GB/s 是每个 GPU 配一块 400 Gb/s 网卡时的带宽。</p>
<div class="bc-bd"><h2 id="hardware">硬件：GPU 与三堵墙</h2><section class="bc-st plain" id="inside"><p class="bc-n"></p><div class="bc-sl"><h3>GPU 的组成：SM、HBM 与对外接口</h3></div><div class="bc-sr"><p>运算与搬运由不同的电路执行，各有上限：运算单元决定算力墙，HBM 的容量决定显存墙，HBM 接口、NVLink、PCIe 与网卡决定带宽墙。</p>
<figure class="fig"><img src="/assets/notes/lc-background/gpu-walls.svg" alt="LSU 与 TMA 的路径经 L2 汇入 HBM 接口，NVLink 连接其他 GPU，PCIe 分别通向主机和网卡。" loading="lazy"><figcaption>SM 与 HBM 之间的数据经 L2 汇入同一个 3.35 TB/s 接口<sup class="cite">[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup>，图中规格取自 H100 SXM，网卡按每个 GPU 一块 400 Gb/s 计算。</figcaption></figure>
<table class="lc-table"><thead><tr><th>部件</th><th>H100 SXM</th></tr></thead><tbody>
<tr><td>SM<sup class="cite">[<a href="#ref-2">2</a>]</sup></td><td>132 个，每个有 4 个 Tensor Core（矩阵乘专用）、128 个 FP32 单元</td></tr>
<tr><td>片上存储<sup class="cite">[<a href="#ref-2">2</a>]</sup></td><td>每个 SM 256 KB 寄存器堆、256 KB SRAM（L1 与 shared memory 共用）；全部 SM 共享 50 MB L2</td></tr>
<tr><td>HBM<sup class="cite">[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup></td><td>5 个 DRAM 堆叠，与 die 封装在一起，共 80 GB</td></tr>
<tr><td>搬运电路<sup class="cite">[<a href="#ref-2">2</a>]</sup></td><td>LSU 执行读写指令；TMA 在 HBM 与 shared memory 之间异步搬运整块数据</td></tr>
<tr><td>对外接口<sup class="cite">[<a href="#ref-1">1</a>]</sup></td><td>NVLink、PCIe Gen5 x16</td></tr>
</tbody></table>
<p>kernel 是一次启动的 GPU 程序，它的线程分成若干 block，每个 block 分配到一个 SM 上执行，block 内的线程经 shared memory 交换数据<sup class="cite">[<a href="#ref-11">11</a>]</sup>；线程每 32 个组成一个 warp，warp scheduler 以 warp 为单位发射指令。</p></div></section><section class="bc-st plain" id="memory"><p class="bc-n"></p><div class="bc-sl"><h3>显存墙：HBM 容量</h3></div><div class="bc-sr"><p>H100 SXM 的 HBM 是 80 GB<sup class="cite">[<a href="#ref-1">1</a>]</sup>。算力或带宽受限时，同样的工作耗时更长；同时驻留的数据超过 HBM 容量时，显存分配失败（out of memory）。7B 模型的训练状态每个参数 16 字节<sup class="cite">[<a href="#ref-39">39</a>]</sup>，共 112 GB，超过 80 GB。存储越靠近运算单元，容量越小、延迟越低，显存墙指最大的一级 HBM。HBM 放不下的数据可以放到主机内存，用时经 PCIe 搬运：DGX B200 的主机内存是 2 TB，8 个 GPU 的 HBM 合计 1440 GB<sup class="cite">[<a href="#ref-9">9</a>]</sup>；ZeRO-Offload 把一部分训练状态和参数更新放到 CPU 上<sup class="cite">[<a href="#ref-16">16</a>]</sup>，见<a href="/notes/lc-data-parallel/zh/">《数据并行》</a>。</p><table class="lc-table"><thead><tr><th>层次</th><th>位置</th><th>容量</th><th>访问延迟（周期）</th></tr></thead><tbody>
<tr><td>寄存器</td><td>每个 SM</td><td>256 KB</td><td>—</td></tr>
<tr><td>L1 / shared memory</td><td>每个 SM</td><td>256 KB，shared memory 最多 228 KB</td><td>shared memory 约 29，L1 约 41</td></tr>
<tr><td>L2 cache</td><td>全部 SM 共享</td><td>50 MB</td><td>约 263</td></tr>
<tr><td>HBM</td><td>die 外，同一封装内</td><td>80 GB</td><td>约 479</td></tr>
</tbody></table>
<p class="lc-note">容量是 H100 SXM 的规格<sup class="cite">[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup>，延迟是 Luo et al. 在 H800 PCIe 上测得的值<sup class="cite">[<a href="#ref-15">15</a>]</sup>。</p></div></section><section class="bc-st plain" id="compute"><p class="bc-n"></p><div class="bc-sl"><h3>算力墙：Tensor Core 与数值精度</h3></div><div class="bc-sr"><p>H100 SXM 的 BF16 Tensor Core 稠密峰值是 989 TFLOP/s<sup class="cite">[<a href="#ref-1">1</a>]</sup>。峰值等于 SM 数 × 每个 SM 每周期的运算量 × 频率：V100 有 80 个 SM，每个 SM 8 个 Tensor Core，每个每周期做 64 次 FP16 乘加，频率 1.53 GHz<sup class="cite">[<a href="#ref-3">3</a>]</sup>，峰值为 80 × 8 × 64 × 2 FLOP × 1.53 GHz ≈ 125 TFLOP/s。Tensor Core 的输入精度越低，每周期完成的乘加越多。PyTorch 中 FP32 的矩阵乘默认不用 TF32，不经过 Tensor Core，由 FP32 单元执行；混合精度改用 BF16 Tensor Core，峰值约为 FP32 单元的 15 倍、TF32 Tensor Core 的 2 倍，见<a href="/notes/lc-single-gpu/zh/">《单个 GPU》</a>。</p><table class="lc-table"><thead><tr><th>执行单元</th><th>精度</th><th>H100 SXM 峰值</th></tr></thead><tbody>
<tr><td>FP32 单元</td><td>FP32</td><td>67 TFLOP/s</td></tr>
<tr><td>Tensor Core</td><td>TF32</td><td>约 495 TFLOP/s</td></tr>
<tr><td>Tensor Core</td><td>BF16 / FP16</td><td>989 TFLOP/s</td></tr>
<tr><td>Tensor Core</td><td>FP8</td><td>1979 TFLOP/s</td></tr>
</tbody></table>
<p class="lc-note">NVIDIA 规格表中 Tensor Core 的数值按结构化稀疏给出<sup class="cite">[<a href="#ref-1">1</a>]</sup>，本表取其一半，即稠密峰值。</p></div></section><section class="bc-st plain" id="links"><p class="bc-n"></p><div class="bc-sl"><h3>带宽墙：HBM、NVLink、PCIe 与跨节点网络</h3></div><div class="bc-sr"><p>搬运时间等于字节数 ÷ 实际带宽，各级链路的带宽逐级相差约一个数量级：HBM 是 NVLink 的约 7 倍，NVLink 是跨节点网络的 9 倍，HBM 是跨节点网络的约 67 倍；芯片内 shared memory 约为 HBM 的 10 倍（A100 上约 19 TB/s）<sup class="cite">[<a href="#ref-14">14</a>]</sup>，算子融合和 FlashAttention 把中间结果留在这一级。H100 节点中 NVLink 连接 8 个 GPU，Blackwell 一代的 NVL72 把 72 个 GPU 连在同一个 NVLink 域内<sup class="cite">[<a href="#ref-10">10</a>]</sup>。</p><figure class="fig"><img src="/assets/notes/lc-background/node-links.svg" alt="节点内 GPU 通过 NVLink 互连，每个 GPU 的 PCIe 分别通向主机和网卡" loading="lazy"><figcaption>节点内 GPU 之间走 NVLink，与主机内存或其他节点交换数据都要经过 GPU 的 PCIe。</figcaption></figure>
<table class="lc-table"><thead><tr><th>链路</th><th>硬件</th><th>峰值带宽</th><th>主线中经过它的数据</th></tr></thead><tbody>
<tr><td>HBM<sup class="cite">[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup></td><td>5 个 HBM3 堆叠，接 die 上的 10 个 512 位 memory controller</td><td>3.35 TB/s</td><td>权重、激活；<a href="#phases">decode</a> 读的 KV cache</td></tr>
<tr><td>NVLink<sup class="cite">[<a href="#ref-2">2</a>]</sup></td><td>18 条链路，每条每向 25 GB/s</td><td>450 GB/s</td><td>TP 的 all-reduce</td></tr>
<tr><td>PCIe</td><td>Gen5 x16，连接 CPU 与主机内存</td><td>64 GB/s</td><td>ZeRO-Offload；从主机内存取回的 KV cache</td></tr>
<tr><td>跨节点网络</td><td>集群配置：每个 GPU 一块 400 Gb/s 网卡，经 PCIe 连接 GPU</td><td>50 GB/s</td><td>DP、PP、EP；P/D 分离的 KV cache</td></tr>
</tbody></table>
<p class="lc-note">HBM 按读写合计；NVLink、PCIe 按单向计，规格表的 900 GB/s、128 GB/s 是两个方向之和<sup class="cite">[<a href="#ref-1">1</a>, <a href="#ref-2">2</a>]</sup>；网络按每个 GPU 的网卡计，Llama 3 405B 的训练集群使用 400 Gb/s 的互连<sup class="cite">[<a href="#ref-27">27</a>]</sup>。</p></div></section><section class="bc-st plain" id="roofline"><p class="bc-n"></p><div class="bc-sl"><h3>roofline 与 arithmetic intensity</h3></div><div class="bc-sr"><p>一个 kernel 做 $$W$$ FLOP，按每个数只读写一次计，读写显存 $$Q$$ 字节，arithmetic intensity $$I = W/Q$$。时间的下界是 $$W/F$$ 与 $$Q/B$$ 中的较大者（$$F$$：峰值算力，$$B$$：显存带宽）：$$I$$ 低于 $$F/B$$ 时后者大，称 memory-bound（带宽墙）；高于时称 compute-bound（算力墙）。H100（BF16）的 ridge point $$F/B$$ 是 989 TFLOP/s ÷ 3.35 TB/s ≈ 295 FLOP/byte。推导与实测见<a href="/notes/roofline/zh/">《Roofline 模型》</a>。本书的带宽墙和算力墙分别对应 roofline 中的 memory-bound 和 compute-bound；带宽墙还包括 GPU 之间和节点之间的链路。</p><figure class="fig"><img src="/assets/notes/lc-background/roofline.svg" alt="按 arithmetic intensity 排列，RMSNorm 在 ridge point 左侧，线性层（n = 4096）在右侧" loading="lazy"><figcaption style="text-align: left">ridge point 左侧的 RMSNorm 是 memory-bound，对应带宽墙；右侧 n = 4096 的线性层是 <span style="white-space: nowrap">compute-bound</span>，对应算力墙。</figcaption></figure>
<table class="lc-table"><thead><tr><th>算子（BF16）</th><th>场景</th><th>$$I$$（FLOP/byte）</th><th>H100 上</th></tr></thead><tbody>
<tr><td>线性层，$$M = N = K = n$$</td><td>训练、prefill</td><td>$$n/3$$；$$n = 4096$$ 时约 1365</td><td>compute-bound</td></tr>
<tr><td>线性层，$$M = b$$ 远小于 $$K$$、$$N$$</td><td>decode，$$b$$ 个请求</td><td>约 $$b$$</td><td>$$b < 295$$ 时 memory-bound</td></tr>
<tr><td>RMSNorm</td><td>每个元素读、写各一次，约 4 FLOP</td><td>约 1</td><td>memory-bound</td></tr>
<tr><td>残差加</td><td>读两个元素、写一个，1 FLOP</td><td>约 0.17</td><td>memory-bound</td></tr>
</tbody></table>
<p class="lc-note">线性层 $$Y = XA$$（$$M \times K$$ 乘 $$K \times N$$）：运算量 $$W = 2MNK$$，读写的字节数 $$Q = 2(MK + KN + MN)$$。</p></div></section><section class="bc-st plain" id="overlap"><p class="bc-n"></p><div class="bc-sl"><h3>计算与搬运的重叠</h3></div><div class="bc-sr"><p>计算与搬运完全重叠时，算子的时间才接近 <a href="#roofline">roofline</a> 的下界；重叠缩短时间，不减少搬运的字节。</p>
<ul>
<li>芯片内：H100 每个 SM 最多驻留 64 个 warp<sup class="cite">[<a href="#ref-2">2</a>]</sup>，一个 warp 等待 HBM 数据时，warp scheduler 发射其他已就绪 warp 的指令（latency hiding）<sup class="cite">[<a href="#ref-11">11</a>]</sup>。</li>
<li>主机与 GPU 之间：传输由 copy engine 执行<sup class="cite">[<a href="#ref-19">19</a>]</sup>，主机内存用 pinned memory、传输放在独立的 stream 中，才能可靠地与计算重叠<sup class="cite">[<a href="#ref-12">12</a>]</sup>。</li>
<li>GPU 之间：通信由 GPU 上的 kernel 执行，运行时占用 SM<sup class="cite">[<a href="#ref-18">18</a>]</sup>；DeepSeek-V3 在 H800 SXM 的 132 个 SM 中分出 20 个执行自研的跨节点 all-to-all<sup class="cite">[<a href="#ref-17">17</a>]</sup>。</li>
<li>训练框架：PyTorch DDP 在反向计算的同时 all-reduce 已算完的梯度桶（<a href="/notes/lc-data-parallel/zh/#bucket">梯度分桶</a>）<sup class="cite">[<a href="#ref-20">20</a>]</sup>，FSDP 提前取回下一层的参数（<a href="/notes/lc-data-parallel/zh/#fsdp-impl">参数预取</a>）<sup class="cite">[<a href="#ref-21">21</a>]</sup>。</li>
</ul>
<p>每次启动 kernel 或发起通信有微秒量级的固定开销，与处理的数据量无关<sup class="cite">[<a href="#ref-22">22</a>]</sup>。</p></div></section><section class="bc-st plain" id="tiling-pipelining"><p class="bc-n"></p><div class="bc-sl"><h3>矩阵乘：分块与流水</h3></div><div class="bc-sr"><ul>
<li>分块：H100 每个 SM 的 shared memory 最多 228 KB<sup class="cite">[<a href="#ref-2">2</a>]</sup>，每个 thread block 只算输出的一块，读进的每个数在块内多次使用<sup class="cite">[<a href="#ref-13">13</a>]</sup>。</li>
<li>流水：计算第 $$k$$ 块时读第 $$k+1$$ 块，与约 479 个时钟周期的显存读取延迟（H800 实测）重叠<sup class="cite">[<a href="#ref-15">15</a>]</sup>。</li>
<li>Ampere 的 cp.async 让数据从显存直接写入 shared memory、不经寄存器，线程发出后不必等待<sup class="cite">[<a href="#ref-6">6</a>]</sup>；Hopper 的 TMA 由一个线程发起整块搬运，地址由硬件生成<sup class="cite">[<a href="#ref-2">2</a>]</sup>。</li>
<li>CUTLASS 把块尺寸、流水级数、数据类型和布局做成模板参数<sup class="cite">[<a href="#ref-13">13</a>]</sup>。</li>
<li>cuBLAS 实测 H100 的 FP16 矩阵乘是 788 TFLOP/s，约为峰值的 80%（见<a href="/notes/roofline/zh/">《Roofline 模型》</a>）。</li>
</ul></div></section><section class="bc-st plain" id="generations"><p class="bc-n"></p><div class="bc-sl"><h3>三堵墙的逐代变化：V100 到 B200</h3></div><div class="bc-sr"><p>从 V100 到 B200，16 位 Tensor Core 峰值达到原来的 18 倍，HBM 带宽 8.9 倍，NVLink 6 倍，HBM 容量 5.6 倍；DGX B200 每个 GPU 仍配一块 400 Gb/s 网卡<sup class="cite">[<a href="#ref-9">9</a>]</sup>，NVLink 是它的 18 倍。ridge point（见 <a href="#roofline">roofline</a> 一节）从 V100 的约 139 升到 H100 的约 295 FLOP/byte，算力增长不缩短 memory-bound 算子的时间。batch 小的 decode 属于这一类，见<a href="/notes/lc-inference/zh/">《单个实例》</a>；量化和 speculative decoding 以多做运算换取少读显存，用的是增长更快的算力。</p><table class="lc-table"><thead><tr><th>GPU</th><th>16 位 Tensor Core</th><th>HBM 容量</th><th>HBM 带宽</th><th>NVLink</th><th>ridge point</th></tr></thead><tbody>
<tr><td>V100 SXM2<sup class="cite">[<a href="#ref-4">4</a>]</sup></td><td>125 TFLOP/s</td><td>32 GB</td><td>0.9 TB/s</td><td>150 GB/s</td><td>约 139</td></tr>
<tr><td>A100 SXM<sup class="cite">[<a href="#ref-5">5</a>]</sup></td><td>312 TFLOP/s</td><td>80 GB</td><td>2.04 TB/s</td><td>300 GB/s</td><td>约 153</td></tr>
<tr><td>H100 SXM<sup class="cite">[<a href="#ref-1">1</a>]</sup></td><td>989 TFLOP/s</td><td>80 GB</td><td>3.35 TB/s</td><td>450 GB/s</td><td>约 295</td></tr>
<tr><td>H200 SXM<sup class="cite">[<a href="#ref-7">7</a>]</sup></td><td>989 TFLOP/s</td><td>141 GB</td><td>4.8 TB/s</td><td>450 GB/s</td><td>约 206</td></tr>
<tr><td>B200<sup class="cite">[<a href="#ref-8">8</a>, <a href="#ref-9">9</a>]</sup></td><td>2250 TFLOP/s</td><td>180 GB</td><td>8 TB/s</td><td>900 GB/s</td><td>约 281</td></tr>
</tbody></table>
<p class="lc-note">16 位取稠密峰值，V100 为 FP16，其余为 BF16。B200 一行由 HGX B200 与 DGX B200 的 8 GPU 合计值除以 8 得到，其中算力 36 PFLOP/s 按稀疏给出，先除以 2。NVLink 按单向计<sup class="cite">[<a href="#ref-10">10</a>]</sup>。ridge point 单位 FLOP/byte。</p></div></section><h2 id="model">模型：Transformer</h2><p class="bc-goal">当前的 LLM 几乎都采用 Transformer<sup class="cite">[<a href="#ref-23">23</a>]</sup>：embedding、$$L$$ 层 attention 与 FFN、输出层。参数量 $$\Phi$$ 决定训练状态 $$16\Phi$$ 字节，每个 token 的运算 $$6\Phi$$ 决定训练总运算量 $$6\Phi D$$（$$D$$：训练的 token 总数），attention 的 $$n \times n$$ 分数矩阵与每层的 K、V 决定激活与 KV cache 的大小。</p><section class="bc-st plain" id="tokens"><p class="bc-n"></p><div class="bc-sl"><h3>embedding 与输出层</h3></div><div class="bc-sr"><p>文本由分词器（BPE 等）切成 token<sup class="cite">[<a href="#ref-24">24</a>]</sup>。embedding 是 $$V \times d$$ 的矩阵（$$V$$：词表大小，$$d$$：模型宽度），每个 token 取其中一行；最后一层的输出乘 $$d \times V$$ 的输出投影，得到每个位置的 logits。</p>
<ul>
<li>输入 embedding 是查表，不做乘加；它的 $$Vd$$ 个参数计入 $$\Phi$$，Llama 3 70B（词表 128K，$$d = 8192$$）约 1.05B 个<sup class="cite">[<a href="#ref-27">27</a>]</sup>。</li>
<li>模型越小，embedding 占比越高：Gemma 2B 占总参数的 21%<sup class="cite">[<a href="#ref-29">29</a>]</sup>，Llama 3 8B 约 6.5%。</li>
<li>Gemma 的 2B、7B 与 Qwen2 的 0.5B、1.5B 让输入 embedding 与输出投影共用一个矩阵<sup class="cite">[<a href="#ref-28">28</a>, <a href="#ref-29">29</a>]</sup>，少存一份 $$Vd$$。</li>
<li>输出投影每个 token 前向 $$2dV$$ FLOP；logits 有 token 数 × $$V$$ 个数，Llama 3 8B 一条 8192 token 的序列在 FP32 中约 4.2 GB。</li>
<li>Llama 3 的词表从 32K 换成 128K 后，英文样本中每个 token 平均从 3.17 个字符增至 3.94 个<sup class="cite">[<a href="#ref-25">25</a>, <a href="#ref-27">27</a>]</sup>，同样文本的 token 数约减少 20%，输出投影的参数和运算则随 $$V$$ 增加。</li>
</ul><figure class="fig"><img src="/assets/notes/lc-background/transformer-block.svg" alt="token 经 embedding、L 层和输出投影得到 logits，每层有 attention 与 FFN 两个子层" loading="lazy"><figcaption>每层的两个子层前各有一处归一化，各有一条残差；标准 MHA、FFN 中间宽度 4d 时，参数集中在 attention 的 4d² 与 FFN 的 8d²。绿色的矩阵乘受算力限制，蓝色的逐元素运算和查表受显存带宽限制。</figcaption></figure></div></section><section class="bc-st plain" id="attention"><p class="bc-n"></p><div class="bc-sl"><h3>Attention 与 causal mask</h3></div><div class="bc-sr"><p>attention 让每个位置直接读取前文各位置，运算与激活中因此出现 $$n^2$$ 项（$$n$$：序列长度）。</p>
<ul>
<li>每层每个 head 有 $$n \times n$$ 的分数矩阵 $$S$$ 与权重 $$P$$，$$n = 4096$$ 时一个 head 的 $$S$$ 是 32 MiB（BF16）。FlashAttention 不把它们写回显存<sup class="cite">[<a href="#ref-14">14</a>]</sup>，见<a href="/notes/lc-single-gpu/zh/#flashattention">《单个 GPU》</a>；CP 把序列切到多个 GPU 上，见<a href="/notes/lc-model-parallel/zh/#cp">《模型并行》</a>。</li>
<li>causal mask 让每个位置只看见自己及之前的位置，其余分数置为 $$-\infty$$，softmax 后权重为 0，训练时整段序列因此可以一起算。</li>
<li>RoPE 在每层按位置旋转 $$Q$$、$$K$$，两者的点积只通过位置差依赖位置<sup class="cite">[<a href="#ref-33">33</a>]</sup>；它没有参数，逐元素运算相对矩阵乘可以忽略。</li>
</ul><div class="lc-formula">\[ O = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + M\right) V \]<p class="fnote">$$Q$$、$$K$$、$$V$$：$$n \times d$$ 矩阵，由输入分别乘 $$d \times d$$ 的 $$W_Q$$、$$W_K$$、$$W_V$$ 得到，$$O$$ 再乘 $$W_O$$<sup class="cite">[<a href="#ref-23">23</a>]</sup>；$$S = QK^\top/\sqrt{d}$$；$$M$$：causal mask。多头时 $$d$$ 换成每个 head 的维数 $$d/H$$。</p></div></div></section><section class="bc-st plain" id="heads"><p class="bc-n"></p><div class="bc-sl"><h3>多头 attention 与 K、V</h3></div><div class="bc-sr"><p>标准 MHA 固定总宽度 $$d$$：$$W_Q$$、$$W_K$$、$$W_V$$ 的输出各分成 $$H$$ 段，每段 $$d/H$$ 维，每个 head 独立做一次 attention，输出拼接后乘 $$W_O$$<sup class="cite">[<a href="#ref-23">23</a>]</sup>。GPT-3 175B 有 96 个 head，每个 128 维<sup class="cite">[<a href="#ref-30">30</a>]</sup>。</p>
<ul>
<li>投影仍是 4 个 $$d \times d$$ 矩阵，$$QK^\top$$ 与乘 $$V$$ 在 $$H$$ 个 head 上合计各 $$n^2 d$$ 次乘加，参数量和矩阵乘的运算量与单头相同；softmax 的元素数是 $$Hn^2$$，随 $$H$$ 增长。</li>
<li>每层每个 token 的 K、V 合计 $$2d$$ 个数，$$L$$ 层共 $$2Ld$$，即每个 token 的 KV cache：Llama 2 7B（32 层，$$d = 4096$$，BF16）是 512 KiB<sup class="cite">[<a href="#ref-26">26</a>]</sup>。</li>
<li>MQA、GQA 让多个 query head 共用一组 K、V<sup class="cite">[<a href="#ref-31">31</a>]</sup>，MLA 把 K、V 压缩成短向量<sup class="cite">[<a href="#ref-32">32</a>]</sup>，都减少每个 token 的 KV cache，见<a href="/notes/lc-inference/zh/#kv-heads">《单个实例》</a>。</li>
<li>head 之间互不依赖，TP 按 head 切分 attention，见<a href="/notes/lc-model-parallel/zh/#tp">《模型并行》</a>。</li>
</ul></div></section><section class="bc-st plain" id="ffn"><p class="bc-n"></p><div class="bc-sl"><h3>FFN</h3></div><div class="bc-sr"><p>每个 token 的 $$d$$ 维向量单独经过两层全连接，不看其他位置：乘 $$d \times 4d$$ 的矩阵，经过非线性函数，再乘 $$4d \times d$$ 的矩阵<sup class="cite">[<a href="#ref-23">23</a>]</sup>。</p>
<ul>
<li>标准 MHA、FFN 中间宽度 $$4d$$、忽略偏置与归一化时，FFN 每层 $$8d^2$$ 个参数，attention 投影 $$4d^2$$，FFN 占 2/3；$$L$$ 层合计 $$12Ld^2$$，GPT-3 175B（$$L = 96$$，$$d = 12288$$）按此式是 173.9B<sup class="cite">[<a href="#ref-30">30</a>]</sup>。</li>
<li>SwiGLU 用三个矩阵，中间宽度取 $$8d/3$$ 时参数量和运算量与两个矩阵的版本相同<sup class="cite">[<a href="#ref-34">34</a>]</sup>，LLaMA 采用<sup class="cite">[<a href="#ref-26">26</a>]</sup>。</li>
<li>MoE 把 FFN 换成多个结构相同的 expert，每个 token 只经过其中几个，见<a href="/notes/lc-moe/zh/">《稀疏模型》</a>。</li>
</ul></div></section><section class="bc-st plain" id="norm"><p class="bc-n"></p><div class="bc-sl"><h3>残差与归一化</h3></div><div class="bc-sr"><p>每个子层的输出是 $$x + f(\text{Norm}(x))$$（$$f$$ 是 attention 或 FFN），即每层的两个子层前各有一处归一化（Pre-Norm）<sup class="cite">[<a href="#ref-26">26</a>]</sup>。</p>
<ul>
<li>残差没有参数<sup class="cite">[<a href="#ref-35">35</a>]</sup>，GPT-3 的全部归一化参数约 470 万个，相对 175B 可以忽略。</li>
<li>RMSNorm 与残差加都是 memory-bound（见 <a href="#roofline">roofline</a> 一节的表），靠算子融合减少读写，见<a href="/notes/lc-single-gpu/zh/#fusion">《单个 GPU》</a>。</li>
<li>LayerNorm 与 RMSNorm 在每个 token 自己的 $$d$$ 维内求统计量，不跨 token、不跨序列，训练与逐 token 生成的计算相同<sup class="cite">[<a href="#ref-36">36</a>]</sup>；SP 因此可以按序列切分它们<sup class="cite">[<a href="#ref-38">38</a>]</sup>，见<a href="/notes/lc-model-parallel/zh/#sp">《模型并行》</a>。</li>
<li>RMSNorm 去掉 LayerNorm 中减均值的一步，少一次归约<sup class="cite">[<a href="#ref-37">37</a>]</sup>，LLaMA 采用<sup class="cite">[<a href="#ref-26">26</a>]</sup>。</li>
</ul></div></section><section class="bc-st plain" id="totals"><p class="bc-n"></p><div class="bc-sl"><h3>参数量 Φ、运算量 6ΦD 与激活</h3></div><div class="bc-sr"><p>$$6\Phi D$$ 是 dense 模型的近似，不计 attention 分数部分和重算<sup class="cite">[<a href="#ref-40">40</a>]</sup>。激活放不下时的做法见<a href="/notes/lc-single-gpu/zh/#checkpointing">《单个 GPU》</a>，训练状态放不下时见<a href="/notes/lc-data-parallel/zh/">《数据并行》</a>。</p><table class="lc-table"><thead><tr><th>量</th><th>大小</th><th>说明</th></tr></thead><tbody>
<tr><td>参数量 $$\Phi$$</td><td>$$12Ld^2 + Vd$$</td><td>输入 embedding 与输出投影不共用时 $$Vd$$ 计两次</td></tr>
<tr><td>每个 token 的训练运算</td><td>$$6\Phi$$ FLOP</td><td>每个参数前向一次乘加（$$2\Phi$$），反向求对输入和对参数的梯度（约 $$4\Phi$$）；不共用的输入 embedding 只查表，不产生运算</td></tr>
<tr><td>attention 分数部分<sup class="cite">[<a href="#ref-40">40</a>]</sup></td><td>每层每个 token 约 $$6nd$$ FLOP</td><td>只计 causal mask 下有效的位置；与参数部分之比约 $$n/(12d)$$，Llama 3 405B（$$d = 16384$$）<sup class="cite">[<a href="#ref-27">27</a>]</sup>$$n = 8192$$ 时约 4%，128K 时约 67%</td></tr>
<tr><td>训练状态<sup class="cite">[<a href="#ref-39">39</a>]</sup></td><td>$$16\Phi$$ 字节</td><td>BF16 的参数、梯度各 2 字节，FP32 的参数副本与 Adam 的两个统计量各 4 字节；ZeRO 论文称 model states</td></tr>
<tr><td>每层激活<sup class="cite">[<a href="#ref-38">38</a>]</sup></td><td>$$34bnd + 5Hbn^2$$ 字节</td><td>GPT 结构、BF16、不用并行，$$b$$ 是序列数；$$5Hbn^2$$ 是每个 head 的 softmax 输出、dropout 输出与 dropout mask，各 2、2、1 字节</td></tr>
</tbody></table></div></section><section class="bc-st plain" id="asymmetry"><p class="bc-n"></p><div class="bc-sl"><h3>训练与生成的不对称</h3></div><div class="bc-sr"><p>训练时矩阵乘是 compute-bound；逐 token 生成（<a href="#phases">decode</a>）时 batch 小则是 memory-bound。两者的界线见 <a href="#roofline">roofline</a> 一节。</p>
<p>causal mask 下，前文每个位置在每一层的 K、V 不受后面 token 的影响，存下来之后每步只算新 token，即 KV cache，见<a href="/notes/lc-inference/zh/#kv-cache">《单个实例》</a>；不存时，第 $$t$$ 步要对前面全部 $$t$$ 个 token 重算每一层，生成 $$n$$ 个 token 时参数部分的运算从约 $$2\Phi n$$ 增至约 $$\Phi n^2$$。</p><table class="lc-table"><thead><tr><th></th><th>训练</th><th>生成</th></tr></thead><tbody>
<tr><td>一次前向的输入</td><td>整段序列错开一位作为输入和目标（teacher forcing），所有位置同时计算</td><td>每个请求 1 个新 token，第 $$t$$ 个生成后才能算第 $$t + 1$$ 个</td></tr>
<tr><td>矩阵乘</td><td>矩阵乘矩阵</td><td>每个请求是矩阵乘向量；$$b$$ 个请求合批后是 $$b$$ 行的矩阵乘矩阵</td></tr>
<tr><td>arithmetic intensity</td><td>一条 8192 token 的序列经过 Llama 3 8B 的 FFN 升维矩阵（4096 × 14336）<sup class="cite">[<a href="#ref-27">27</a>]</sup>，输入、权重、输出各读写一次时约 2300</td><td>BF16 下，$$b$$ 个请求共读权重时约为 $$b$$ FLOP/byte</td></tr>
</tbody></table>
<p class="lc-note">Llama 2 7B 每步读 13.5 GB 权重，H100 上每步至少约 4 ms，batch 为 1 时算力用到不足 1%。</p></div></section><h2 id="terms">推理与 RL 的术语</h2><section class="bc-st plain" id="phases"><p class="bc-n"></p><div class="bc-sl"><h3>prefill、decode 与延迟指标</h3></div><div class="bc-sr"><ul><li>prefill 把整段输入一次送进模型，算出第一个 token；decode 逐个生成之后的 token。</li><li>TTFT 是从请求到达到输出第一个 token 的时间，包含排队和 prefill。</li><li>对延迟的要求称为 SLO；DistServe 把满足 SLO 的请求比例达到目标时每个 GPU 能承受的最大请求速率称为 goodput<sup class="cite">[<a href="#ref-41">41</a>]</sup>。</li></ul><figure class="fig"><img src="/assets/notes/lc-background/phases.svg" alt="一个请求先排队，prefill 一次算完整段输入，decode 逐个生成 token；TTFT 包含排队和 prefill" loading="lazy"><figcaption>prefill 一次算完整段输入，受算力限制（绿色）；decode 每步只生成 1 个 token，却要读一遍权重和 KV cache，受显存带宽限制（蓝色）。</figcaption></figure></div></section><section class="bc-st plain" id="rl-step"><p class="bc-n"></p><div class="bc-sl"><h3>RL post-training 的一步</h3></div><div class="bc-sr"><ul>
<li>rollout：对一批 prompt 生成回答，GRPO 每个 prompt 采样一组<sup class="cite">[<a href="#ref-45">45</a>]</sup>。</li>
<li>打分：reward model（InstructGPT）<sup class="cite">[<a href="#ref-42">42</a>]</sup>或规则（DeepSeek-R1-Zero：检查答案、运行测试用例）<sup class="cite">[<a href="#ref-43">43</a>]</sup>。</li>
<li>更新：PPO、GRPO 是 on-policy 算法：样本来自本轮 rollout 时的参数，同一批样本上的多次梯度更新靠重要性比率和裁剪容许小的偏离<sup class="cite">[<a href="#ref-44">44</a>, <a href="#ref-45">45</a>]</sup>；来自更落后参数的样本称为 off-policy，落后过多时训练效果下降。</li>
</ul></div></section><section class="bc-st plain" id="placement"><p class="bc-n"></p><div class="bc-sl"><h3>RL：训练引擎与推理引擎的共置和分离</h3></div><div class="bc-sr"><p>推理引擎生成回答，训练引擎更新参数。</p>
<table class="lc-table"><thead><tr><th></th><th>共置</th><th>分离</th></tr></thead><tbody>
<tr><td>GPU<sup class="cite">[<a href="#ref-46">46</a>]</sup></td><td>两个引擎在同一组 GPU 上轮流运行</td><td>两个引擎各用一组 GPU，各自选择 GPU 数和并行方式</td></tr>
<tr><td>显存</td><td>一个引擎运行时，另一个释放显存或把参数 offload 到 CPU 内存</td><td>每个 GPU 只放一个引擎</td></tr>
<tr><td>参数同步</td><td>在这组 GPU 之间重新切分</td><td>经跨节点网络传输</td></tr>
</tbody></table>
<p class="lc-note"><a href="/notes/lc-rl/zh/">《RL post-training》</a>各环除注明外按分离部署。</p></div></section></div>
</div>

## 参考文献 {#sources}

<ol class="lc-refs" markdown="0">
<li id="ref-1"><span class="topic">H100 SXM 的峰值算力、显存容量与带宽、NVLink、PCIe</span>：NVIDIA，<a href="https://www.nvidia.com/en-us/data-center/h100/">H100 GPU 产品规格</a></li>
<li id="ref-2"><span class="topic">H100 的 SM 数与 SM 组成、L2、寄存器、shared memory、HBM3 堆叠、NVLink 链路、PCIe 两个方向的带宽、TMA、每个 SM 最多 64 个 warp</span>：NVIDIA，<a href="https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/">NVIDIA Hopper Architecture In-Depth</a>，2022</li>
<li id="ref-3"><span class="topic">Tensor Core 每周期的乘加数、V100 的 SM 数与频率</span>：NVIDIA，<a href="https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf">NVIDIA Tesla V100 GPU Architecture</a>（白皮书），2017</li>
<li id="ref-4"><span class="topic">V100 的显存、带宽与 NVLink</span>：NVIDIA，<a href="https://images.nvidia.com/content/technologies/volta/pdf/volta-v100-datasheet-update-us-1165301-r5.pdf">NVIDIA V100 Tensor Core GPU</a>（数据手册）</li>
<li id="ref-5"><span class="topic">A100 的规格</span>：NVIDIA，<a href="https://www.nvidia.com/en-us/data-center/a100/">NVIDIA A100 产品规格</a></li>
<li id="ref-6"><span class="topic">Ampere 的异步复制指令（cp.async）</span>：NVIDIA，<a href="https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/">NVIDIA Ampere Architecture In-Depth</a>，2020</li>
<li id="ref-7"><span class="topic">H200 的规格</span>：NVIDIA，<a href="https://www.nvidia.com/en-us/data-center/h200/">H200 GPU 产品规格</a></li>
<li id="ref-8"><span class="topic">B200 的算力（36 PFLOP/s，稀疏）、HBM 带宽与 NVLink</span>：NVIDIA，<a href="https://www.nvidia.com/en-us/data-center/hgx/">NVIDIA HGX Platform</a></li>
<li id="ref-9"><span class="topic">B200 的显存、主机内存与网卡</span>：NVIDIA，<a href="https://www.nvidia.com/en-us/data-center/dgx-b200/">DGX B200</a></li>
<li id="ref-10"><span class="topic">各代 NVLink 的带宽与 NVLink 域的大小</span>：NVIDIA，<a href="https://www.nvidia.com/en-us/data-center/nvlink/">NVLink 与 NVLink Switch</a></li>
<li id="ref-11"><span class="topic">block、warp，以及 warp 的调度与 latency hiding</span>：NVIDIA，CUDA Programming Guide：<a href="https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html">Programming Model</a>、<a href="https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html">Advanced Kernel Programming</a></li>
<li id="ref-12"><span class="topic">stream，异步传输与 pinned memory</span>：NVIDIA，CUDA Programming Guide：<a href="https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html">Asynchronous Execution</a></li>
<li id="ref-13"><span class="topic">CUTLASS</span>：NVIDIA，<a href="https://github.com/NVIDIA/cutlass">CUTLASS</a>与 <a href="https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md">Efficient GEMM in CUDA</a></li>
<li id="ref-14"><span class="topic">A100 的 shared memory 带宽（约 19 TB/s）；FlashAttention</span>：Dao et al.，<a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>，NeurIPS 2022</li>
<li id="ref-15"><span class="topic">各级存储的访问延迟（H800 PCIe）</span>：Luo et al.，<a href="https://arxiv.org/abs/2402.13499">Benchmarking and Dissecting the Nvidia Hopper GPU Architecture</a>，2024</li>
<li id="ref-16"><span class="topic">ZeRO-Offload</span>：Ren et al.，<a href="https://arxiv.org/abs/2101.06840">ZeRO-Offload: Democratizing Billion-Scale Model Training</a>，USENIX ATC 2021</li>
<li id="ref-17"><span class="topic">DeepSeek-V3 用 20 个 SM 执行跨节点 all-to-all</span>：DeepSeek-AI，<a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report</a>，2024</li>
<li id="ref-18"><span class="topic">NCCL 的集合通信在 GPU 上以 kernel 执行</span>：NVIDIA，<a href="https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html">Overview of NCCL</a></li>
<li id="ref-19"><span class="topic">copy engine 与 kernel 执行的重叠</span>：Mark Harris，<a href="https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/">How to Overlap Data Transfers in CUDA C/C++</a>（NVIDIA 博客），2012</li>
<li id="ref-20"><span class="topic">DDP 的梯度分桶与重叠</span>：Li et al.，<a href="https://arxiv.org/abs/2006.15704">PyTorch Distributed: Experiences on Accelerating Data Parallel Training</a>，VLDB 2020</li>
<li id="ref-21"><span class="topic">FSDP 的参数预取</span>：Zhao et al.，<a href="https://arxiv.org/abs/2304.11277">PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel</a>，VLDB 2023</li>
<li id="ref-22"><span class="topic">kernel 启动的固定开销</span>：Alan Gray，<a href="https://developer.nvidia.com/blog/cuda-graphs/">Getting Started with CUDA Graphs</a>（NVIDIA 博客），2019</li>
<li id="ref-23"><span class="topic">Transformer 的结构</span>：Vaswani et al.，<a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>，2017</li>
<li id="ref-24"><span class="topic">BPE</span>：Sennrich et al.，<a href="https://arxiv.org/abs/1508.07909">Neural Machine Translation of Rare Words with Subword Units</a>，ACL 2016</li>
<li id="ref-25"><span class="topic">Llama 2 的词表（32K）</span>：Touvron et al.，<a href="https://arxiv.org/abs/2307.09288">Llama 2: Open Foundation and Fine-Tuned Chat Models</a>，2023</li>
<li id="ref-26"><span class="topic">LLaMA 的 Pre-Norm、RMSNorm 与 SwiGLU；Llama 2 7B 的层数与宽度</span>：Touvron et al.，<a href="https://arxiv.org/abs/2302.13971">LLaMA: Open and Efficient Foundation Language Models</a>，2023</li>
<li id="ref-27"><span class="topic">Llama 3 的词表与压缩率、各规模的层数、宽度与 FFN 维数；Llama 3 405B 训练集群的 400 Gb/s 互连</span>：Llama Team，<a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models</a>，2024</li>
<li id="ref-28"><span class="topic">Qwen2 的 embedding 共用</span>：Qwen Team，<a href="https://arxiv.org/abs/2407.10671">Qwen2 Technical Report</a>，2024</li>
<li id="ref-29"><span class="topic">Gemma 的 embedding 参数量与共用</span>：Gemma Team，<a href="https://arxiv.org/abs/2403.08295">Gemma: Open Models Based on Gemini Research and Technology</a>，2024</li>
<li id="ref-30"><span class="topic">GPT-3 175B 的层数、宽度与 head 数</span>：Brown et al.，<a href="https://arxiv.org/abs/2005.14165">Language Models are Few-Shot Learners</a>，NeurIPS 2020</li>
<li id="ref-31"><span class="topic">GQA（与 MQA）</span>：Ainslie et al.，<a href="https://arxiv.org/abs/2305.13245">GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints</a>，EMNLP 2023</li>
<li id="ref-32"><span class="topic">MLA</span>：DeepSeek-AI，<a href="https://arxiv.org/abs/2405.04434">DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model</a>，2024</li>
<li id="ref-33"><span class="topic">RoPE</span>：Su et al.，<a href="https://arxiv.org/abs/2104.09864">RoFormer: Enhanced Transformer with Rotary Position Embedding</a>，2021</li>
<li id="ref-34"><span class="topic">SwiGLU 与中间宽度</span>：Shazeer，<a href="https://arxiv.org/abs/2002.05202">GLU Variants Improve Transformer</a>，2020</li>
<li id="ref-35"><span class="topic">残差连接</span>：He et al.，<a href="https://arxiv.org/abs/1512.03385">Deep Residual Learning for Image Recognition</a>，2015</li>
<li id="ref-36"><span class="topic">LayerNorm 训练与测试时计算相同</span>：Ba et al.，<a href="https://arxiv.org/abs/1607.06450">Layer Normalization</a>，2016</li>
<li id="ref-37"><span class="topic">RMSNorm</span>：Zhang 与 Sennrich，<a href="https://arxiv.org/abs/1910.07467">Root Mean Square Layer Normalization</a>，NeurIPS 2019</li>
<li id="ref-38"><span class="topic">每层激活的计数，LayerNorm 与 dropout 沿序列维独立</span>：Korthikanti et al.，<a href="https://arxiv.org/abs/2205.05198">Reducing Activation Recomputation in Large Transformer Models</a>，MLSys 2023</li>
<li id="ref-39"><span class="topic">训练状态每个参数 16 字节的构成</span>：Rajbhandari et al.，<a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a>，SC 2020</li>
<li id="ref-40"><span class="topic">attention 分数部分的运算量及其可以略去的条件</span>：Kaplan et al.，<a href="https://arxiv.org/abs/2001.08361">Scaling Laws for Neural Language Models</a>，2020</li>
<li id="ref-41"><span class="topic">goodput 的定义</span>：Zhong et al.，<a href="https://arxiv.org/abs/2401.09670">DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving</a>，OSDI 2024</li>
<li id="ref-42"><span class="topic">reward model 与 RLHF</span>：Ouyang et al.，<a href="https://arxiv.org/abs/2203.02155">Training language models to follow instructions with human feedback</a>，2022</li>
<li id="ref-43"><span class="topic">规则打分（DeepSeek-R1-Zero）</span>：DeepSeek-AI，<a href="https://arxiv.org/abs/2501.12948">DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning</a>，Nature 2025</li>
<li id="ref-44"><span class="topic">PPO</span>：Schulman et al.，<a href="https://arxiv.org/abs/1707.06347">Proximal Policy Optimization Algorithms</a>，2017</li>
<li id="ref-45"><span class="topic">GRPO</span>：Shao et al.，<a href="https://arxiv.org/abs/2402.03300">DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models</a>，2024</li>
<li id="ref-46"><span class="topic">共置与分离</span>：Sheng et al.，<a href="https://arxiv.org/abs/2409.19256">HybridFlow: A Flexible and Efficient RLHF Framework</a>，EuroSys 2025</li>
</ol>
