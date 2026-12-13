# Calls every vcm function under AviSynth+, one frame per call: set the plugin path below and render the script, e.g. with AVSMeter.
LoadPlugin("vcm.dll")

function Show(clip c, string name)
{
    return c.BicubicResize(320, 240).Subtitle(name)
}

src = ColorBars(width=320, height=240, pixel_type="YV24").Trim(0, 3).Subtitle("vcm", size=120, align=5)
rgb = src.ConvertToPlanarRGB()
blur = src.GBlur(ksize=9, sd=3.0)
flip = src.FlipHorizontal()

Interleave( \
    Show(src.Amp(sh=[2, 2, 2], sm=[2, 2, 2]), "Amp"), \
    Show(src.Amp(useclip=1, sclip=blur, sh=[2, 2, 2], sm=[2, 2, 2]), "Amp sclip"), \
    Show(src.Bokeh(blur), "Bokeh"), \
    Show(src.Circles(), "Circles"), \
    Show(ColorBox().Trim(0, 3), "ColorBox"), \
    Show(src.DeBarrel(abc=[0.1, 0.05, 0.01]), "DeBarrel"), \
    Show(src.DeJitter(), "DeJitter"), \
    Show(src.F1QClean(), "F1QClean"), \
    Show(src.F1QLimit(freqs=[100, 200]), "F1QLimit"), \
    Show(src.F1Quiver(filter=[0, 100, 200, 2]), "F1Quiver"), \
    Show(src.F2QBlur(), "F2QBlur"), \
    Show(src.F2QBokeh(blur), "F2QBokeh"), \
    Show(src.F2QCorr(blur), "F2QCorr"), \
    Show(src.F2QLimit(fspec=[20, 30, 10]), "F2QLimit"), \
    Show(src.F2QSharp(), "F2QSharp"), \
    Show(src.F2Quiver(fspec=[1, 2, 100, 200, 2]), "F2Quiver"), \
    Show(src.Fan(), "Fan"), \
    Show(src.Fisheye(), "Fisheye"), \
    Show(src.GBlur(), "GBlur"), \
    Show(src.Grid(), "Grid"), \
    Show(src.Hist(), "Hist"), \
    Show(src.Jitter(type=2), "Jitter"), \
    Show(src.MBlur(), "MBlur"), \
    Show(src.Mean(), "Mean"), \
    Show(src.Median(), "Median"), \
    Show(src.Neural(tclip=blur, iter=2, bestof=1, xpts=3, ypts=3), "Neural"), \
    Show(src.Pattern(), "Pattern"), \
    Show(rgb.Reform(rgb.FlipHorizontal(), rect=[0.1, 0.1, 0.9, 0.9], quad=[0.1, 0.1, 0.9, 0.05, 0.95, 0.9, 0.05, 0.8]).ConvertToYUV444(), "Reform"), \
    Show(src.Rotate(flip, angle=15.0), "Rotate"), \
    Show(src.SaltPepper(), "SaltPepper"), \
    Show(src.StepFilter(), "StepFilter"), \
    Show(src.Variance(lx=10, wd=40, ty=10, ht=40), "Variance"), \
    Show(src.Veed(), "Veed") \
)
Subtitle("SetOpt: " + String(SetOpt()), align=1)
Trim(0, 32)
