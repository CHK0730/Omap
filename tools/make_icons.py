import sys, os
from PySide6 import QtGui, QtCore, QtWidgets
app = QtWidgets.QApplication([])
# usage: python tools/make_icons.py omap/ui   (regenerates the chevron images)
out = sys.argv[1]
cols = {"light": ("#3C3C43", "#C7C7CC"), "dark": ("#EBEBF5", "#48484A")}
def chev(w, h, pts_list, color, path, lw):
    s = 2
    img = QtGui.QImage(w*s, h*s, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    p = QtGui.QPainter(img); p.setRenderHint(QtGui.QPainter.Antialiasing)
    pen = QtGui.QPen(QtGui.QColor(color), lw*s); pen.setCapStyle(QtCore.Qt.RoundCap); pen.setJoinStyle(QtCore.Qt.RoundJoin)
    p.setPen(pen)
    for pts in pts_list:
        p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x*s, y*s) for x, y in pts]))
    p.end(); img.save(path)
for mode, (on, off) in cols.items():
    for state, c in (("", on), ("off_", off)):
        chev(9, 5, [[(1.2, 4.0), (4.5, 1.0), (7.8, 4.0)]], c, f"{out}/chevron_up_{state}{mode}.png", 1.5)
        chev(9, 5, [[(1.2, 1.0), (4.5, 4.0), (7.8, 1.0)]], c, f"{out}/chevron_down_{state}{mode}.png", 1.5)
        chev(7, 11, [[(1.0, 4.0), (3.5, 1.4), (6.0, 4.0)], [(1.0, 7.0), (3.5, 9.6), (6.0, 7.0)]], c, f"{out}/updown_{state}{mode}.png", 1.4)
print(sorted(os.listdir(out)))
