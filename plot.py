import matplotlib.pyplot as plt
import re

losses = []
steps = []
#日志文件需要保存成txt.txt的形式
with open('txt.txt', 'r') as f:
    for line in f:
        # 提取 step 和 loss
        match = re.search(r'\(step=(\d+)\).*?Train Loss: ([\d\.]+)', line)
        if match:
            steps.append(int(match.group(1)))
            losses.append(float(match.group(2)))

print(f"有效loss数量: {len(losses)}")

step_interval = 10000
if steps:
    min_step = steps[0]
    max_step = steps[-1]
    for seg_start in range(min_step, max_step + 1, step_interval):
        seg_end = seg_start + step_interval
        seg_steps = [s for s in steps if seg_start <= s < seg_end]
        seg_losses = [losses[i] for i, s in enumerate(steps) if seg_start <= s < seg_end]
        if seg_steps:
            plt.figure()
            plt.plot(seg_steps, seg_losses)
            plt.xlabel('Step')
            plt.ylabel('Loss')
            plt.title(f'Loss Curve: {seg_start}-{seg_end}')
            plt.savefig(f'loss_{seg_start}_{seg_end}.png')
            plt.close()
            print(f"绘制区间: {seg_start} 到 {seg_end}, 点数: {len(seg_steps)}")
else:
    print("没有找到有效的 step/loss 数据")