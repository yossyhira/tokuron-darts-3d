#!/usr/bin/env python3
"""Create reproducible A4 ArUco / ChArUco printables and measurement diagram.
No unverified measurement coordinates are pre-filled.
"""
from pathlib import Path
from io import BytesIO
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.lib.units import mm

OUT=Path(__file__).parent
A4_W,A4_H=A4
D=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
TARGET_MARKER_IDS=(40,41,42,43)
def find_japanese_font(bold=False):
    # Supports typical Windows installations and the original Linux environment.
    import os
    windows_font_dir = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts'
    choices = (
        [windows_font_dir/'meiryob.ttc', windows_font_dir/'YuGothB.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']
        if bold else
        [windows_font_dir/'meiryo.ttc', windows_font_dir/'YuGothR.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
    )
    for candidate in choices:
        if Path(candidate).is_file():
            return str(candidate)
    raise FileNotFoundError('A Japanese CJK font is required to generate measurement guide; see README.')

FONT = find_japanese_font(False)
FONTB = find_japanese_font(True)

def point(c,x,y):return x*mm,y*mm

def markers():
    p=OUT/'aruco_4markers_A4_150mm.pdf'
    c=canvas.Canvas(str(p),pagesize=A4)
    c.setTitle('ArUco DICT_4X4_50 IDs 40-43, 150 mm square, A4 100 percent')
    for page_index,ID in enumerate(TARGET_MARKER_IDS):
        x0,y0=30,92
        side=150.0
        bitmap=cv2.aruco.generateImageMarker(D,ID,600,borderBits=1)
        assert len(np.unique(bitmap))==2
        # A vector graphic: construct each cell from a genuine OpenCV marker for physical sharpness.
        cell_px=100
        assert bitmap.shape==(600,600)
        grid=np.array([[bitmap[r*100+50,c_*100+50] for c_ in range(6)] for r in range(6)])
        c.setFillColorRGB(1,1,1); c.rect(0,0,A4_W,A4_H,stroke=0,fill=1)
        c.setFillColorRGB(.10,.15,.24)
        c.setFont('Helvetica-Bold',15)
        c.drawString(30*mm,270*mm,f'ArUco marker: ID {ID}')
        c.setFont('Helvetica',9)
        c.drawString(30*mm,260*mm,'DICT_4X4_50 / BLACK SQUARE 150 x 150 mm')
        c.drawString(30*mm,252*mm,'A4 portrait / Print at actual size (100%), no scaling')
        c.setFillColorRGB(0,0,0)
        cell=side/6
        for r in range(6):
            for col in range(6):
                if grid[r,col]<128:
                    c.rect((x0+col*cell)*mm,(y0+(5-r)*cell)*mm,cell*mm,cell*mm,stroke=0,fill=1)
        # Alignment ticks on quiet zone, not part of fiducial itself.
        c.setStrokeColorRGB(.6,.65,.7);c.setLineWidth(.5)
        xc=x0+side/2;yc=y0+side/2
        for pos in [x0-14,x0+side+14]:
            c.line(pos*mm,(yc-4)*mm,pos*mm,(yc+4)*mm)
        for pos in [y0-14,y0+side+14]:
            c.line((xc-4)*mm,pos*mm,(xc+4)*mm,pos*mm)
        c.setStrokeColorRGB(.2,.4,.6)
        c.line(30*mm,70*mm,130*mm,70*mm)
        c.line(30*mm,68*mm,30*mm,72*mm)
        c.line(130*mm,68*mm,130*mm,72*mm)
        c.setFont('Helvetica',10)
        c.drawString(137*mm,69*mm,'100 mm')
        c.setFont('Helvetica',9)
        c.drawString(30*mm,56*mm,'Measure the black-square side after printing: expected 150.0 mm.')
        c.drawString(30*mm,49*mm,'Measure the line above: expected 100.0 mm.')
        c.drawString(30*mm,42*mm,'Use the CENTER of the BLACK SQUARE for target-relative X/Y.')
        c.drawString(30*mm,35*mm,'Keep a white margin around the square. Do not crop it flush.')
        c.setFont('Helvetica',8)
        c.drawString(30*mm,23*mm,f'Page {page_index+1}/4  |  ID {ID}  |  Generated with OpenCV {cv2.__version__}')
        c.showPage()
    c.save()
    return p

def charuco():
    p=OUT/'charuco_calibration_A4_7x10_24mm.pdf'
    c=canvas.Canvas(str(p),pagesize=A4)
    c.setTitle('ChArUco calibration A4: 7 by 10 squares, 24 mm square, 17 mm marker')
    board=cv2.aruco.CharucoBoard((7,10),24.,17.,D)
    img=board.generateImage((1680,2400),marginSize=0,borderBits=1)
    assert img.shape == (2400,1680)
    c.setFillColorRGB(1,1,1);c.rect(0,0,A4_W,A4_H,fill=1,stroke=0)
    c.drawImage(ImageReader(Image.fromarray(img)),21*mm,28.5*mm,width=168*mm,height=240*mm,mask='auto')
    c.setFont('Helvetica',8)
    c.setFillColorRGB(.1,.25,.4)
    c.drawString(21*mm,15*mm,'ChArUco 7 x 10 / square 24 mm / ArUco 17 mm / DICT_4X4_50')
    c.drawString(21*mm,9*mm,'A4 / actual size 100% / no fit to page')
    c.setStrokeColorRGB(.1,.3,.55);c.setLineWidth(.8)
    c.line(55*mm,282*mm,155*mm,282*mm)
    c.line(55*mm,280*mm,55*mm,284*mm)
    c.line(155*mm,280*mm,155*mm,284*mm)
    c.setFont('Helvetica',8)
    c.drawCentredString(105*mm,286*mm,'100 mm SCALE CHECK')
    c.save()
    return p

def make_guide_page1():
    W,H=2480,3508
    im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im)
    font=lambda s,b=False:ImageFont.truetype(FONTB if b else FONT,s,index=0)
    N='#172338';M='#617188';BLUE='#16639a';ORANGE='#df7034'
    d.rounded_rectangle((100,110,W-100,H-110),radius=36,outline='#cad7e4',width=5)
    d.text((165,150),'実測ガイド 1/2｜正面から見た配置',font=font(66,True),fill=N)
    d.text((165,260),'的の中心と各マーカーの黒い正方形の中心との距離を測ります．',font=font(36),fill=M)
    # draw diagram target centered, markers 4 corner
    cx,cy=1235,1320; radius=525
    d.ellipse((cx-radius,cy-radius,cx+radius,cy+radius),fill='#e8f2fb',outline='#223a55',width=15)
    d.ellipse((cx-320,cy-320,cx+320,cy+320),fill='#e9f7e9',outline='#7892a8',width=7)
    d.ellipse((cx-150,cy-150,cx+150,cy+150),fill='#f9dfb5',outline='#7892a8',width=7)
    d.ellipse((cx-62,cy-62,cx+62,cy+62),fill='#e4788f',outline='#9c4057',width=6)
    d.line((cx-800,cy,cx+800,cy),fill=BLUE,width=10)
    d.line((cx,cy-765,cx,cy+765),fill=BLUE,width=10)
    d.polygon([(cx+800,cy),(cx+775,cy-13),(cx+775,cy+13)],fill=BLUE)
    d.polygon([(cx,cy+765),(cx-13,cy+737),(cx+13,cy+737)],fill=BLUE)
    d.text((cx+810,cy-38),'X+',font=font(39,True),fill=BLUE)
    d.text((cx+20,cy+737),'Y+',font=font(39,True),fill=BLUE)
    d.ellipse((cx-17,cy-17,cx+17,cy+17),fill='#101c34')
    d.text((cx+30,cy+30),'的の中心：原点(0, 0)',font=font(32,True),fill=N)
    # markers centers chosen for diagram only, not physical config
    poses={40:(550,635),41:(1920,635),42:(550,2005),43:(1920,2005)}
    for ID,(x,y) in poses.items():
        side=194
        d.rectangle((x-side//2,y-side//2,x+side//2,y+side//2),fill='black',outline='black',width=2)
        for r in range(4):
            for col in range(4):
                if ((ID+2*r+3*col)%5) in [1,3]:
                    xx=x-64+col*32;yy=y-64+r*32
                    d.rectangle((xx,yy,xx+30,yy+30),fill='white')
        d.line((x-16,y,x+16,y),fill=ORANGE,width=7)
        d.line((x,y-16,x,y+16),fill=ORANGE,width=7)
        d.text((x-45,y+108),f'ID {ID}',font=font(35,True),fill=N)
        # horizontal distance from target center x line to marker center
        d.line((cx,y,x,y),fill=ORANGE,width=6)
        # vertical from target center horizontal axis to marker center
        d.line((x,cy,x,y),fill=ORANGE,width=6)
        d.text((min(x,cx)+30,y-50),f'X{ID}',font=font(31,True),fill=ORANGE)
        d.text((x+18,(cy+y)//2),f'Y{ID}',font=font(31,True),fill=ORANGE)
    d.text((165,2280),'計測の仕方',font=font(54,True),fill=N)
    lines=[
        '① 的の中心を定め，その位置に小さな印を付けます．',
        '② マーカーの「黒い正方形」の中心を各IDで求めます．',
        '③ X方向：的中心の縦線からマーカー中心までの左右距離．',
        '④ Y方向：的中心の横線からマーカー中心までの上下距離．',
        '⑤ 単位はmm．左はXマイナス，上はYマイナスです．',
        '⑥ マーカー4枚のすべてでX，Yを測って記録します．',
    ]
    for j,l in enumerate(lines): d.text((168,2390+j*105),l,font=font(37),fill=N)
    d.rounded_rectangle((162,3080,2300,3270),radius=20,fill='#eaf4fd')
    d.text((205,3110),'注意：この図の配置寸法は「模式図」です．',font=font(40,True),fill=BLUE)
    d.text((205,3176),'図の数字ではなく，設置後に実際に測った値を入力してください．',font=font(34),fill=BLUE)
    d.text((170,3360),'配置：ID 40 左上 / 41 右上 / 42 左下 / 43 右下　｜　X右＋，Y下＋',font=font(31),fill=M)
    return im

def make_guide_page2():
    W,H=2480,3508
    im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im)
    font=lambda s,b=False:ImageFont.truetype(FONTB if b else FONT,s,index=0)
    N='#172338';M='#617188';BLUE='#16639a';ORANGE='#df7034'
    d.rounded_rectangle((100,110,W-100,H-110),radius=36,outline='#cad7e4',width=5)
    d.text((165,150),'実測ガイド 2/2｜横から見た奥行き',font=font(66,True),fill=N)
    d.text((165,260),'Z方向は，的の前面とマーカーの印刷面との前後差を測ります．',font=font(36),fill=M)
    # side view
    d.text((195,465),'カメラ側',font=font(42,True),fill=BLUE)
    d.polygon([(180,605),(480,605),(480,1125),(180,1125)],fill='#dfe5ed',outline='#3b4a60')
    d.ellipse((280,770,485,970),fill='#314961',outline='#223348',width=6)
    d.ellipse((345,834,420,911),fill='#9cc5ec',outline='#18364e',width=4)
    d.text((205,1170),'C615',font=font(40),fill=N)
    # target surface x = 1700, marker plane = 1850 (behind target)
    d.rectangle((1680,540,1710,1160),fill='#f0a3b2',outline='#a24c65',width=3)
    d.rectangle((1850,475,1880,1220),fill='#5e9cc8',outline='#1b4b6b',width=3)
    d.line((1700,435,1700,1290),fill='#9f4560',width=5)
    d.line((1865,435,1865,1290),fill=BLUE,width=5)
    d.line((1700,1315,1865,1315),fill=ORANGE,width=9)
    d.polygon([(1700,1315),(1732,1297),(1732,1333)],fill=ORANGE)
    d.polygon([(1865,1315),(1832,1297),(1832,1333)],fill=ORANGE)
    d.text((1740,1355),'Z0〜Z3',font=font(39,True),fill=ORANGE)
    d.text((1420,365),'的の表面',font=font(42,True),fill='#9f4560')
    d.text((1820,290),'マーカーの印刷面',font=font(42,True),fill=BLUE)
    d.text((165,1570),'Zの符号',font=font(54,True),fill=N)
    lns=[
       '原点：的の表面中心 (0, 0, 0) mm',
       'Zプラス：カメラから見て，的の裏側（奥）方向',
       'マーカーが的より奥なら Zはプラス，手前ならマイナス',
       'すべて同一平面なら各マーカーのZは0mm',
       'ただし，実際に同一平面だと確認してから0を入力します．',
    ]
    for j,s in enumerate(lns):d.text((170,1690+j*98),s,font=font(37),fill=N)
    d.text((165,2285),'設定ファイルへ入力する項目',font=font(54,True),fill=N)
    for j,s in enumerate(['ID 40：X40, Y40, Z40','ID 41：X41, Y41, Z41','ID 42：X42, Y42, Z42','ID 43：X43, Y43, Z43','共通：マーカー黒枠の一辺（実測値，基準150mm）']):
        d.text((185,2400+j*97),s,font=font(38),fill=N)
    d.rounded_rectangle((165,2945,2295,3270),radius=24,fill='#fff3e8')
    d.text((200,2980),'重要：表面の前後差を無視しない',font=font(43,True),fill='#9b4a1b')
    d.text((200,3065),'PnPはマーカー面の位置を推定するため，的の表面との',font=font(34),fill='#9b4a1b')
    d.text((200,3125),'距離差がある場合，その分だけ中心位置を補正します．',font=font(34),fill='#9b4a1b')
    d.text((170,3360),'※ ロボット原点の距離が必要なら，カメラ取付位置も別途測定が必要です．',font=font(31),fill=M)
    return im

def guides():
    p=OUT/'measurement_guide_XYZ_A4.pdf'
    q=OUT/'measurement_guide_XYZ_preview.png'
    pages=[make_guide_page1(),make_guide_page2()]
    pages[0].resize((1240,1754)).save(q)
    c=canvas.Canvas(str(p),pagesize=A4)
    for im in pages:
        c.drawImage(ImageReader(im),0,0,width=A4_W,height=A4_H)
        c.showPage()
    c.save()
    return p

if __name__=='__main__':
    for fn in [markers,charuco,guides]:print(fn())
