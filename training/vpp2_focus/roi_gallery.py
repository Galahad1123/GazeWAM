"""Static gallery; usable via a browser or a localhost HTTP server."""
from html import escape
from pathlib import Path


def write_gallery(output, reports):
    output = Path(output)
    cards = []
    for row in reports:
        stem = f'task{row["task"]:02d}_demo{row["demo"]:03d}'
        cards.append(f'''<section><h2>{escape(stem)}</h2>
<video controls playsinline preload="none" poster="{stem}.jpg">
<source src="{stem}.mp4" type="video/mp4">
当前浏览器无法播放视频，请使用下方链接下载。</video>
<p><a href="{stem}.mp4">直接打开 MP4</a> · <a href="{stem}.jpg">查看预览图</a> · <a href="{stem}.json">预测记录</a></p></section>''')
    document = '''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LIBERO-10 完整轨迹 ROI 可视化</title>
<style>
html{background:#202124;color:#eee}body{margin:0 auto;max-width:1400px;padding:24px;font:16px/1.65 sans-serif}
a{color:#8ab4f8}section{margin:28px 0;padding:16px;border:1px solid #555;border-radius:8px}
video{display:block;width:100%;height:auto;aspect-ratio:21/8;background:#111}h1{font-size:26px}h2{font-size:20px}
.note{background:#303134;padding:16px;border-radius:8px}
</style></head><body><h1>LIBERO-10 完整轨迹 ROI 可视化</h1>
<div class="note"><p>左：真实未来并集框（绿色）。中：Query 500 预测框（红色）与真值（绿色）。右：Mask 300 预测区域（青色）与真值（绿色）。</p>
<p>背景是真实 RGB。ROI 覆盖当前起约 3.2 秒，而不是当前帧检测框。每 0.2 秒预测一次，以 5 fps 播放，没有时序平滑。</p>
<p>最后不足 3.2 秒时，不存在完整窗口的真值，因此不显示绿色框；预测仍保留。</p>
<p>请用独立浏览器打开本页。若应用内预览空白，可通过本地 HTTP 地址访问；也可以使用每段下方的 MP4 链接。</p></div>
''' + '\n'.join(cards) + '\n</body></html>\n'
    temporary = output / 'index.html.tmp'
    temporary.write_text(document, encoding='utf-8')
    temporary.replace(output / 'index.html')
