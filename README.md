# 1 对 1 动态空间占据博弈

第一阶段 M1–M3。两个主体在矩形场地内同时控制加速度，争夺同一个圆形区域。有效占据需要本方位于目标半径内、对方位于竞争缓冲区外，并持续达到指定帧数。A 的终局收益为胜 +1、负 −1、平 0，B 取相反数。

最终目标、后续里程碑及验收标准见 [研发路线](ROADMAP.md)。

## 构建与复现

C++ 核心需要支持 C++11 的编译器和 GNU Make。Python 绑定在 Linux 上使用 pybind11，与参考求解器共用 C++ 状态转移。

```sh
make core
./build/test_game

python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make test PYTHON=python

export PYTHONPATH="$PWD/build${PYTHONPATH:+:$PYTHONPATH}"
python -m reference.run baseline --episodes 100 --a greedy --b arrival
python -m reference.run dp1d
python -m reference.run dp2d
python -m reference.run hji --csv /tmp/space-hji.csv
```

也可用 Python 的 `SpaceEnv` 接口。两队各自获得角色排序后的 22 维观测，且在同一步提交两个动作。标量奖励为 A 的收益，`info["reward_B"]` 给出 B 的收益。时限是任务本身的一部分，超时平局属于 `terminated`。

```python
from space_env import SpaceEnv

env = SpaceEnv()
observations, info = env.reset(seed=7)
observations, reward_a, terminated, truncated, info = env.step([1, 0], [-1, 0])
```

## 参数与状态转移

默认配置是便于复现的小场地实验值，单位为 SI。配置文件允许空白换行，依次读取下表各行。

| 行 | 参数顺序 | 默认值 |
| --- | --- | --- |
| 1 | 场长、场宽、时间步、回合时限 | 20、14、0.1、5 |
| 2 | A 的最大速度、最大加速度、身体半径 | 7、5、0.35 |
| 3 | B 的最大速度、最大加速度、身体半径 | 7、5、0.35 |
| 4 | 目标半径、竞争缓冲距离、持有时长 | 1、0.5、0.3 |

- 主动动作从方形裁剪并投影到单位圆，速度投影到速度圆；自由运动使用半隐式欧拉。场地边界约束球员中心，身体半径用于球员间碰撞。
- 在一步内按积分后速度的直线段检查最近距离。若预期轨迹会穿透，使用当前球员连线为法向，约束新相对位置在安全半空间内，在该凸约束下最小化对预测速度的平方修正量。该规则保留墙面切向运动，也覆盖步初和步末均不重叠的交叉轨迹。相对于附件中的步末非凸可行集，这个半空间是保守约束，可能提前减速。接触修正属于环境响应。
- 占据在每步更新位置后采样，按整数帧计时。进入竞争缓冲区立即清零，恰好在最后一帧达标时判胜。计数以步末采样定义。
- `reset` 根据种子生成合法初态，排除身体重叠及任一方已经有效占据的样本。观测使用当前配置的统一尺度归一化，两方以自己在前、对手在后的顺序排列。
- 基准策略包括均匀随机动作、朝目标施加加速度，以及依据无墙、无速度上限的单体二阶模型估计拦截时间的近似到达策略。后者实际执行时依然经过 C++ 约束，在目标内优先制动。

## 参考解的适用范围

**有限动作动态规划。** `dp1d` 从共线且横向速度为零的状态出发，双方各有三个纵向控制动作。 `dp2d` 每方从九个平面控制指令中选择。两者对短时域可达状态树做逆推，每个节点求解双方同时行动的零和矩阵博弈。默认示例分别为 4 步和 3 步。状态不作网格量化，动作集受限，返回值适用于所选动作集、场景和时限。每次求解的根节点策略附有最大最小差值。示例也可通过 C++ 绑定设置位置、速度、计数和剩余帧数后调用 `solve_game`。

**简化二维 HJI。** 用 (d_A,d_B) 表示两名平面运动者各自距目标圆盘的距离，采用一阶独立径向运动，终局收益取 (d_B-d_A)，单位为米。两方都采用最大速度向圆盘运动，因此在剩余时长 (t) 下解析值为 (max(d_B-v_Bt,0)-max(d_A-v_At,0))。使用特征线回溯和网格插值来验证数值解。该例的简化条件移除了惯性、碰撞和持续占据计时。带这些机制的参考结果由上面的有限动作动态规划给出。

## 已复现的结果

| 验证 | 结果 |
| --- | --- |
| C++ 核心 | 通过运动约束、迎面穿越、贴墙接触、时间步收敛、终局和 200 种子确定性与角色对称性检查 |
| Python | 6 项测试通过，覆盖混合均衡、动态规划、HJI 网格加密和两动作接口 |
| 一维参考场景 | 值 +1，根策略鞍点间隙 0，访问 459 个非终局状态。双方固定等待时为平局 |
| 二维参考场景 | 值 +1，根策略鞍点间隙 0，访问 6,643 个非终局状态 |
| 简化 HJI | 默认网格在全部网格点的最大绝对误差为 0.037186 米 |
| 贪心 A 对近似到达 B | 默认 100 个种子中 A 胜 15、B 胜 82、平 3。结果描述固定基准的交叉对抗 |

## M4 · 连续动作自博弈

CPU 上用双方独立 Actor 和学习 A 方期望收益的集中式 Critic。使用完整回合终局回报，折扣因子为 1。检查点含模型、优化器、配置、回合采样状态和随机数状态。

```sh
python -m pip install -r requirements-learning.txt
make test
export PYTHONPATH="$PWD/build${PYTHONPATH:+:$PYTHONPATH}"
python -m learning.run train runs/m4.pt --iterations 40 --episodes 32
python -m learning.run train runs/m4.pt --resume --iterations 5
python -m learning.run evaluate runs/m4.pt --split validation --games 200
python -m learning.run evaluate runs/m4.pt --split test --games 200
```

训练使用 1000000 及以上的初态种子，固定验证集从 1000 开始，独立测试集从 3000 开始。评估同一初态下轮换受测策略的角色，报告胜负平、净胜收益和配对初态的 Hoeffding 区间；区间按独立初态抽样的假设解释。对一维参考树，把纵向动作分箱为三个离散指令，计算固定策略对的收益及两侧精确最佳响应界。该响应检查仅适用于参考树和分箱策略。

## M5 · 历史策略池与近似最佳响应

```sh
python -m learning.psro runs/m4.pt runs/m5.pt --rounds 2 --oracle-iterations 5 --episodes 16 --games 40
```

A 和 B 各维护一个冻结策略池。在固定初态上交叉对战，求收益矩阵的混合策略。每局开始按混合权重抽取冻结对手，分别训练 A、B 的新近似响应并加入策略池。最终用额外训练的响应与池内混合策略在独立初态上比较。报告中的矩阵鞍点间隙只衡量池内有限博弈；测试集响应增益受训练预算和抽样误差影响。

## M6 · 动态空间价值场

```sh
python -m learning.field runs/m5.pt runs/field.csv --png runs/field.png --cols 8 --rows 6 --trials 32
```

固定球员初态，扫描候选目标中心。用池内混合策略独立抽取每局双方策略，拟合胜、平、负三种概率，再用另一组轨迹核对。棋盘格交替留出目标位置，CSV 同时记录拟合概率、独立蒙特卡洛概率和逐点区间。价值为 A 胜率减 B 胜率。区间覆盖 0 时保留空间优势不确定性。结果描述指定策略池与指定初态；可用 `--velocity-a`、`--velocity-b` 和 `--remaining` 重新计算反事实局面。

## M7 · 多人无球协同

```sh
python -m team.occupation --players 2 --games 100
python -m team.occupation --players 3 --games 100
```

团队占据要求至少一名队员在目标内，以及对方全员在竞争区外。团队计时连续，同队可以交接占据者。多人运动复用 C++ 的球员约束和扫掠检测，按固定顺序迭代处理接触；密集接触在有限轮未收敛时，该步冻结移动。评估将最近人争夺、其余人补位的协同基准与全员直接争夺进行配对比较。默认 100 个初态各交换一次角色，协同策略在 2 对 2 获得 88 胜、87 负、25 平，在 3 对 3 获得 88 胜、88 负、24 平。

## M8 · 小场有球战术

```sh
python -m team.match --players 2 --games 50
python -m team.match --players 5 --games 50 --replay runs/small-sided.json
```

仿真包含持球、移动、低平传球、射门、移动球员的扫掠拦截、抢断、进球与出界。使用球员路径与球路的首个交点判定事件，最后一帧的进球优先于超时。抢断之后，在双方分开之前，刚失去球权的球员不能立即反抢同一球员，避免静态接触反复交换球权。回放记录每步动作、事件、球权和状态。

默认实验对固定初态比较直追与接应策略，按每个种子的双边局面分组估计净进球差的区间。该配置下接应策略的净进球差在 2 对 2 为 −0.25，在 5 对 5 为 −0.46；两者的区间都跨过 0。

## M9 · 11 对 11 有限时域场景

```sh
python -m team.delivery scenario shooting runs/shooting.json --seed 21
python -m team.delivery replay runs/shooting.json runs/replay.json --html runs/replay.html
python -m team.delivery verify runs/replay.json
python -m team.delivery evaluate runs/tactics.json --groups 20
python -m team.delivery field runs/tactical-field.csv --groups 8
```

默认场地是 105 × 68 米，场景时限为 12 秒。支持推进、压迫、攻守转换和射门机会四类场景。可复制生成的场景 JSON 并修改 22 名球员及球的初态。回放输出可逐帧重算校验，HTML 支持播放、暂停和拖动进度。Python 的 `play` 也能接收自定义策略函数，并用同一运动与球权规则评估。

战术价值扫描强制第一脚传球朝向候选网格点，随后恢复相同策略，对比不干预第一脚时的净进球结果。CSV 记录进失球概率、基准净进球、差值及逐点区间。目标位置用于定义出球方向，球在途中仍可被双方截获。

默认比较使用每类 20 个种子，双方各作为一次被评估方。被评估方使用接应或直追，对手固定直追。

| 场景 | 接应策略净进球差 | 95% 区间 | 接应策略结局 |
| --- | ---: | ---: | --- |
| 推进 | −0.600 | [−1.815, 0.615] | 24 失球、2 出界、14 超时 |
| 压迫 | −0.550 | [−1.765, 0.665] | 22 失球、18 超时 |
| 攻守转换 | −0.425 | [−1.640, 0.790] | 17 失球、23 超时 |
| 射门机会 | 0.000 | [−1.215, 1.215] | 40 进球 |

各组区间均跨过 0。默认推进、压迫和攻守转换实验每组约耗时 9 秒，射门场景约 0.3 秒，具体耗时随机器而异。19 项 Python 测试和 C++ 运动检查通过。该版本采用简化低平球、接触与终局规则，11 对 11 策略目前为规则基准。连续动作均衡、神经战术策略和真实比赛校准仍是研究工作。
