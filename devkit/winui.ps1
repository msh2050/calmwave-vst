<#
  Real-input helpers for testing plugin windows (Windows, PowerShell 7).
  Dot-source it:   . .\devkit\winui.ps1

  Get-ProcessWindows <name>             list visible top-level windows of a process (handle, rect, title)
  Move-Window <hwnd> <x> <y>            move a window without resizing it
  Invoke-RealClick <x> <y> [-HoldMs]    move the real cursor, hover ~500 ms, press, release  (screen coords)
  Invoke-RealWheel <x> <y> <notches>    real mouse wheel (+ up, - down) at screen coords
  Save-WindowImage <hwnd> <w> <h> <png> PrintWindow capture; works when the window is covered by others
  Save-ScreenRegion <x> <y> <w> <h> <png>  plain screen capture

  Lessons: posting window messages did not reach egui windows; real input with a hover pause did.
  Make sure nothing (a video player!) covers the window before using the real-input functions.
#>
Add-Type -AssemblyName System.Drawing
if (-not ('WinUi.Native' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
namespace WinUi {
  public static class Native {
    delegate bool EnumProc(IntPtr h, IntPtr l);
    [DllImport("user32.dll")] static extern bool EnumWindows(EnumProc p, IntPtr l);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr h);
    [DllImport("user32.dll")] static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
    [DllImport("user32.dll")] static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
    [DllImport("user32.dll")] public static extern void mouse_event(uint f, uint dx, uint dy, int d, UIntPtr e);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);
    [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int w, int ht, uint flags);
    [StructLayout(LayoutKind.Sequential)] struct RECT { public int L, T, R, B; }

    public static List<string> WindowsOf(uint pid) {
      var res = new List<string>();
      EnumWindows((h, l) => {
        uint owner; GetWindowThreadProcessId(h, out owner);
        if (owner == pid && IsWindowVisible(h)) {
          var sb = new StringBuilder(256); GetWindowText(h, sb, 256);
          RECT r; GetWindowRect(h, out r);
          res.Add(h.ToInt64() + "|" + r.L + "," + r.T + "|" + (r.R - r.L) + "x" + (r.B - r.T) + "|" + sb);
        }
        return true;
      }, IntPtr.Zero);
      return res;
    }
    public static void Click(int x, int y, int holdMs) {
      SetCursorPos(x, y); System.Threading.Thread.Sleep(500);
      mouse_event(2, 0, 0, 0, UIntPtr.Zero); System.Threading.Thread.Sleep(holdMs); mouse_event(4, 0, 0, 0, UIntPtr.Zero);
    }
    public static void Wheel(int x, int y, int notches) {
      SetCursorPos(x, y); System.Threading.Thread.Sleep(600);
      int step = notches > 0 ? 120 : -120;
      for (int i = 0; i != notches; i += (notches > 0 ? 1 : -1)) { mouse_event(0x0800, 0, 0, step, UIntPtr.Zero); System.Threading.Thread.Sleep(300); }
    }
  }
}
'@
}

function Get-ProcessWindows([string]$Name) {
    foreach ($p in Get-Process -Name $Name -ErrorAction SilentlyContinue) {
        foreach ($line in [WinUi.Native]::WindowsOf([uint32]$p.Id)) {
            $f = $line.Split('|', 4)
            [pscustomobject]@{ Pid = $p.Id; Handle = [int64]$f[0]; Position = $f[1]; Size = $f[2]; Title = $f[3] }
        }
    }
}
function Move-Window([int64]$Handle, [int]$X, [int]$Y) {
    # SWP_NOSIZE (1) | SWP_NOZORDER (4) | SWP_SHOWWINDOW (0x40)
    [void][WinUi.Native]::SetWindowPos([IntPtr]$Handle, [IntPtr]::Zero, $X, $Y, 0, 0, 0x45)
}
function Invoke-RealClick([int]$X, [int]$Y, [int]$HoldMs = 150) { [WinUi.Native]::Click($X, $Y, $HoldMs) }
function Invoke-RealWheel([int]$X, [int]$Y, [int]$Notches) { [WinUi.Native]::Wheel($X, $Y, $Notches) }
function Save-WindowImage([int64]$Handle, [int]$Width, [int]$Height, [string]$Path) {
    $bmp = New-Object System.Drawing.Bitmap $Width, $Height
    $g = [System.Drawing.Graphics]::FromImage($bmp); $dc = $g.GetHdc()
    [void][WinUi.Native]::PrintWindow([IntPtr]$Handle, $dc, 2)
    $g.ReleaseHdc($dc); $g.Dispose()
    $bmp.Save($Path, [System.Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose()
}
function Save-ScreenRegion([int]$X, [int]$Y, [int]$Width, [int]$Height, [string]$Path) {
    $bmp = New-Object System.Drawing.Bitmap $Width, $Height
    [System.Drawing.Graphics]::FromImage($bmp).CopyFromScreen($X, $Y, 0, 0, (New-Object System.Drawing.Size $Width, $Height))
    $bmp.Save($Path, [System.Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose()
}
