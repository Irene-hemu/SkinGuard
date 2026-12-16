"""Render the Chinese briefing figure from aggregate results alone."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT = Path("reports/replay/formal")
INK, TEAL, GRAY, AMBER = "#122F44", "#006F69", "#516B7C", "#AB501E"


def draw():
    pairs = pd.read_csv(OUT/"paired.csv").set_index(["left","right"])
    groups = [("A3","A2","LLM 调度 − 固定规则"), ("C1","B1mirror","连续分 − 双向整数"),
              ("D1","B2","连续融合 − 整数融合"), ("D1","D0","连续融合 − 数值基准"),
              ("D1","C1","连续融合 − 连续分"), ("C2E","E0","扩展融合 − 扩展数值")]
    fig = plt.figure(figsize=(12,6.8),facecolor="#F6F8F8")
    ax = fig.add_axes([0,0,1,1])
    ax.set_xlim(0,1200)
    ax.set_ylim(680,0)
    ax.axis("off")

    def label(x,y,s,size=12,color=INK,bold=False,align="left"):
        font = "Bold" if bold else "Regular"
        fp = FontProperties(fname=f"/usr/share/fonts/opentype/noto/NotoSansCJK-{font}.ttc",size=size)
        ax.text(x,y,s,ha=align,va="center",color=color,fontproperties=fp)

    label(48,40,"SKINGUARD    /    DDI     •     5 折配对复现",11,TEAL,True)
    label(48,92,"融合多挽回 2 例，区间仍包含零",23,INK,True)
    label(48,141,"464 例共同阴性池中有 74 例漏诊。各组均取前 93 例，正值表示左侧方案多挽回的病例数。",12,GRAY)
    label(48,195,"配对方案",11,GRAY,True)
    label(1150,195,"差值及 95% 区间",11,GRAY,True,"right")
    def pos(x):
        return 615 + 23*x
    for x in [-10,-5,0,5,10,15]:
        ax.plot([pos(x)]*2,[218,552],color="#94AAB2" if x==0 else "#D9E3E6",lw=1.4 if x==0 else .8)
        label(pos(x),195,str(x),10,GRAY,False,"center")
    for i,(a,b,name) in enumerate(groups):
        r = pairs.loc[(a,b)]
        y = 244 + i*56
        c = AMBER if i==3 else TEAL
        label(48,y,name,13,c if i==3 else INK,i==3)
        ax.plot([pos(r.low),pos(r.high)],[y,y],color=c,lw=3,solid_capstyle="round")
        ax.scatter(pos(r.delta),y,s=99,color=c,zorder=4,edgecolor="white")
        label(1150,y,f"{r.delta:+.0f}    [{r.low:.0f}, {r.high:.0f}]",13,c,i==3,"right")
    ax.plot([48,1152],[570,570],color="#CAD8DC",lw=1)
    label(48,605,"区间来自 2,000 次病例配对重采样。每次重新排序并分配名额，固定已拟合模型与调度结果。",11,GRAY)
    label(48,638,"视觉读出比较均复用相同参考图。扩展数值模型加入 DINOv2 与 MONET，仅作敏感性分析。",11,GRAY)
    fig.savefig(OUT/"brief.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw()
