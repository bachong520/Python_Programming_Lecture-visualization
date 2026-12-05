"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm,ListedColormap

INK,MUTED,GRID="#1F2A30","#6B7C85","#DCE3E7"
NAMES={0:"setosa",1:"versicolor",2:"virginica"}
FILL=["#D9E7F3","#F7E5CF","#D8E8E2"]
cmap=ListedColormap(FILL)
POINT=["#2F6F9F","#B4692C","#2E7D64"]
CLASS_LEVELS=[-0.5,0.5,1.5,2.5]
norm=BoundaryNorm(CLASS_LEVELS,cmap.N)
PROB_LEVELS=np.linspace(0,1,11)

def _frame(ax,xlabel,ylabel):   #统一样式
    ax.set_xlim(0.6,7.3)
    ax.set_ylim(-0.1,2.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25,lw=0.6,ls=":")
    ax.set_axisbelow(True)
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    for side in ("left","bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED,labelsize=8,length=3,width=0.8)

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    ax.contourf(xx,yy,region,levels=CLASS_LEVELS,cmap=cmap,
                norm=norm,antialiased=False,zorder=0)
    ax.contour(xx,yy,region,levels=[0.5,1.5],colors=INK,
               linewidths=1.1,zorder=2)
    for k,name in enumerate(["setosa","versicolor","virginica"]):
        m=(y==k)
        ax.scatter(X[m,0],X[m,1],s=22,color=POINT[k],label=name,
                   edgecolor="white",linewidth=0.6,zorder=3)
    _frame(ax,"Petal length $x_3$ (cm)","Petal width $x_4$ (cm)")
    ax.legend(loc="upper left",frameon=True,facecolor="white",
              edgecolor="none",framealpha=0.8,fontsize=8,
              title="observed species",title_fontsize=8,
              labelspacing=0.3,handletextpad=0.3)
    ax.set_title("Predicted regions and observed species",loc="left",fontsize=10)

# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    fig=axes[0].figure
    for ax,k,name in zip(axes,range(len(class_names)),class_names):
        prob=probabilities[...,k]
        im=ax.contourf(xx,yy,prob,levels=PROB_LEVELS,cmap="viridis",vmin=0,vmax=1)
        ax.contour(xx,yy,prob,levels=[0.5],colors=INK,
                   linewidths=0.8,linestyle="--",zorder=3)
        ax.plot(5.0,1.2,marker="s",mfc="none",mec=INK,ms=9,mew=1.2,zorder=4)
        ax.annotate("A",xy=(5.0,1.2),xytext=(10,4),textcoords="offset points",
                    fontsize=9,color=INK)
        _frame(ax,"Petal length $x_3$ (cm)","Petal width $x_4$ (cm)")
        ax.set_title(f"P({name})",loc="left",fontsize=10)
        cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.02)
        cb.set_ticks([0,0.5,1])
        cb.ax.tick_params(labelsize=7,length=2)
        cb.outline.set_visible(False)

# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    w2,w3,w4=model.coef_[0]
    b=model.intercept_[0]
    x2=np.linspace(X[:,0].min(),X[:,0].max(),30)
    x3=np.linspace(X[:,1].min(),X[:,1].max(),30)
    X2,X3=np.meshgrid(x2,x3)
    X4=-(X2*w2+X3*w3+b)/w4

    ax.plot_surface(X2,X3,X4,color="#8FA3B0",alpha=0.35,linewidth=0,
                    antialiased=True,shade=False)
    for k in (1,2):
        m=(y==k)
        ax.scatter(X[m,0],X[m,1],X[m,2],s=20,color=POINT[k],edgecolor="white",
                   linewidth=0.6,label=NAMES[k],depthshade=True,alpha=0.95)
    ax.set_xlabel("$x_2$ : sepal width (cm)",labelpad=6)
    ax.set_ylabel("$x_3$ : petal length (cm)",labelpad=6)
    ax.set_zlabel("$x_4$ : petal width (cm)",labelpad=6)
    ax.set_title("3D decision boundary",loc="left",fontsize=11)

    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_alpha(0.0)
        axis.pane.set_edgecolor(MUTED)
    ax.grid(color="#DCE3E7",linewidth=0.6)
    ax.view_init(elev=20,azim=-62)
    ax.set_box_aspect((1,1,0.8))
    leg=ax.legend(loc="upper left",frameon=True,facecolor="black",
                  edgecolor="none",framealpha=0.85,fontsize=8,
                  title="observed",title_fontsize=8)
    ax.set_zlim(X4.min(),X4.max())
    ax.figure.subplots_adjust(left=0.02,right=0.98,bottom=0.02,top=0.92)

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    col=int(np.where(model.classes_==2)[0][0])
    gx2=np.linspace(X[:,0].min(),X[:,0].max(),5)
    gx3=np.linspace(X[:,1].min(),X[:,1].max(),7)
    gx4=np.linspace(X[:,2].min(),X[:,2].max(),5)
    G2,G3,G4=np.meshgrid(gx2,gx3,gx4,indexing="ij")
    probes=np.c_[G2.ravel(),G3.ravel(),G4.ravel()]
    q=model.predict_proba(probes)[:,col]
    fx2=np.linspace(X[:,0].min(),X[:,0].max(),30)
    fx3=np.linspace(X[:,1].min(),X[:,1].max(),40)
    F2,F3=np.meshgrid(fx2,fx3,indexing="ij")
    lo=np.full(F2.shape,X[:,2].min()-1.0)
    hi=np.full(F2.shape,X[:,2].max()+1.0)
    for _ in range(40):
        mid=0.5*(lo+hi)
        p=model.predict_proba(np.c_[F2.ravel(),F3.ravel(),mid.ravel()])[:,col]
        p=p.reshape(F2.shape)
        below=p<0.5
        lo=np.where(below,mid,lo)
        hi=np.where(below,hi,mid)
    F4=0.5*(lo+hi)
    inside=(F4>=X[:,2].min())&(F4<=X[:,2].max())
    F4=np.ma.masked_where(~inside,F4)
    sc=ax.scatter(probes[:,0],probes[:,1],probes[:,2],c=q,cmap="viridis",
                  vmin=0,vmax=1,s=27,alpha=0.9,linewidths=0,depthshade=False)
    ax.plot_surface(F2,F3,F4,color="#5E7A88",alpha=0.45,linewidth=0,
                    antialiased=True,shade=False,rstride=1,cstride=1)
    for k in (1,2):
        m=(y==k)
        ax.scatter(X[m,0],X[m,1],X[m,2],s=46,facecolors="none",edgecolors=POINT[k],
                   linewidths=1.1,label=NAMES[k],depthshade=False)
    ax.set_xlabel("$x_2$: sepal width (cm)",labelpad=4,fontsize=8)
    ax.set_ylabel("$x_3$: petal length (cm)",labelpad=4,fontsize=8)
    ax.set_zlabel("$x_4$: petal width (cm)",labelpad=4,fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_zlim(X[:,2].min(),X[:,2].max())
    ax.view_init(elev=20,azim=-60)
    ax.set_box_aspect((1,1,0.8))
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_alpha(0.0)
        axis.pane.set_edgecolor(MUTED)
    ax.grid(color=GRID,linewidth=0.5)
    ax.set_title("P(virginica) and the q = 0.5 isosurface",loc="left",fontsize=10,)
    ax.legend(loc="upper left",frameon=True,facecolor="white",edgecolor="none",
              framealpha=0.85,fontsize=7,title="observed",title_fontsize=7)
    cb=ax.figure.colorbar(sc,ax=ax,shrink=0.5,pad=0.05,fraction=0.03)
    cb.set_ticks([0,0.5,1])
    cb.set_label("q = P(virginica)",fontsize=8)
    cb.outline.set_visible(False)
    ax.figure.subplots_adjust(left=0.02,right=0.85,bottom=0.04,top=0.94)

# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")
