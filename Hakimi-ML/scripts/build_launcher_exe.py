"""Generate a crisp multi-size cat-ear waveform icon, compile HakimiLauncher.exe,
and place a shortcut on the user's Desktop.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = ROOT / "scripts" / "dashboard_ui"
ICO_PATH = UI_DIR / "hakimi_rl.ico"
EXE_OUT = ROOT / "HakimiLauncher.exe"
CS_PATH = UI_DIR / "_launcher_stub.cs"


def build_icon(out_path: Path) -> None:
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Diagonal indigo -> cyan rounded-square background
    bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = bg.load()
    for y in range(size):
        for x in range(size):
            t = (x + y) / (2.0 * (size - 1))
            r = int(91 * (1 - t) + 58 * t)
            g = int(124 * (1 - t) + 210 * t)
            b = int(255 * (1 - t) + 232 * t)
            px[x, y] = (r, g, b, 255)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([24, 24, size - 24, size - 24], radius=112, fill=255)
    img.paste(bg, (0, 0), mask)

    # Soft inner highlight ring
    draw.rounded_rectangle([32, 32, size - 32, size - 32], radius=104, outline=(255, 255, 255, 70), width=6)

    # Cute cat silhouette outline (filled translucent white + crisp white stroke)
    cat_pts = [
        (124, 200),
        (106, 98),
        (206, 152),
        (256, 144),
        (306, 152),
        (406, 98),
        (388, 200),
        (414, 266),
        (404, 336),
        (360, 392),
        (296, 414),
        (216, 414),
        (152, 392),
        (108, 336),
        (98, 266),
    ]
    draw.polygon(cat_pts, fill=(255, 255, 255, 42))
    draw.line(cat_pts + [cat_pts[0]], fill=(255, 255, 255, 245), width=22, joint="curve")

    # Inner ear accents
    draw.polygon([(140, 176), (132, 134), (174, 158)], fill=(255, 210, 232, 190))
    draw.polygon([(372, 176), (380, 134), (338, 158)], fill=(255, 210, 232, 190))

    # Rising RL trend waveform inside the cat face
    wave = [(154, 310), (218, 258), (272, 300), (358, 212)]
    draw.line(wave, fill=(255, 255, 255, 255), width=28, joint="curve")
    for wx, wy in (wave[0], wave[-1]):
        draw.ellipse([wx - 14, wy - 14, wx + 14, wy + 14], fill=(255, 255, 255, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path), format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    print(f"[build_exe] icon saved -> {out_path}")


def find_csc() -> Path:
    candidates = sorted(Path(r"C:\Windows\Microsoft.NET\Framework64").rglob("csc.exe"))
    if not candidates:
        raise FileNotFoundError("csc.exe not found under Framework64")
    return candidates[-1]


def find_pythonw() -> str:
    exe = Path(sys.executable)
    pw = exe.with_name("pythonw.exe")
    return str(pw if pw.exists() else exe)


def compile_exe(ico_path: Path, exe_out: Path) -> None:
    pyw = find_pythonw().replace("\\", "\\\\")
    script = str(ROOT / "scripts" / "launcher_gui.py").replace("\\", "\\\\")
    workdir = str(ROOT).replace("\\", "\\\\")
    cs_src = f'''
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

static class Program {{
    [STAThread]
    static void Main() {{
        try {{
            string py = "{pyw}";
            string script = "{script}";
            string workdir = "{workdir}";
            if (!File.Exists(script)) {{
                MessageBox.Show("Missing launcher script: " + script, "Hakimi RL", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }}
            var psi = new ProcessStartInfo {{
                FileName = File.Exists(py) ? py : "pythonw.exe",
                Arguments = "\\"" + script + "\\"",
                WorkingDirectory = workdir,
                UseShellExecute = false,
                CreateNoWindow = true,
            }};
            Process.Start(psi);
        }} catch (Exception ex) {{
            MessageBox.Show(ex.Message, "Hakimi RL Launcher Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }}
    }}
}}
'''
    CS_PATH.write_text(cs_src, encoding="utf-8")
    csc = find_csc()
    cmd = [
        str(csc),
        "/nologo",
        "/target:winexe",
        "/optimize+",
        f"/win32icon:{ico_path}",
        f"/out:{exe_out}",
        str(CS_PATH),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    try:
        CS_PATH.unlink()
    except OSError:
        pass
    if res.returncode != 0:
        raise RuntimeError(f"csc failed ({res.returncode}): {res.stdout}\n{res.stderr}")
    print(f"[build_exe] compiled -> {exe_out} ({exe_out.stat().st_size} bytes)")


def create_desktop_shortcut(exe_out: Path, ico_path: Path) -> None:
    ps = f"""
$desk = [Environment]::GetFolderPath('Desktop')
$lnkPath = Join-Path $desk '哈基米RL启动器.lnk'
$sh = New-Object -ComObject WScript.Shell
$sc = $sh.CreateShortcut($lnkPath)
$sc.TargetPath = '{exe_out}'
$sc.WorkingDirectory = '{ROOT}'
$sc.IconLocation = '{ico_path},0'
$sc.Description = 'Hakimi-ML 土豆兄弟 RL 图形化训练启动器'
$sc.Save()
Write-Output $lnkPath
"""
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", ps],
        text=True,
    ).strip()
    print(f"[build_exe] shortcut created -> {out}")


def main() -> None:
    build_icon(ICO_PATH)
    compile_exe(ICO_PATH, EXE_OUT)
    create_desktop_shortcut(EXE_OUT, ICO_PATH)


if __name__ == "__main__":
    main()
