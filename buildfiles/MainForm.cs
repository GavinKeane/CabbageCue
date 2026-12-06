using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Windows.Forms;

namespace AlignerWrapper {
  public partial class MainForm : Form {
    private Process _proc;

    public MainForm() => InitializeComponent();

    private void btnAddVideos_Click(object sender, EventArgs e) {
      using var ofd = new OpenFileDialog { Multiselect = true, Filter = "Video files|*.mp4;*.mov;*.mkv;*.avi;*.wmv;*.m4v|All files|*.*" };
      if (ofd.ShowDialog(this) != DialogResult.OK) return;
      // Add in filename order; videos are processed in list order.
      foreach (string f in ofd.FileNames.OrderBy(f => f, StringComparer.CurrentCultureIgnoreCase))
        lstVideos.Items.Add(f);
    }

    private void btnClearVideos_Click(object sender, EventArgs e) => lstVideos.Items.Clear();

    private void btnTranscript_Click(object sender, EventArgs e) {
      using var ofd = new OpenFileDialog { Filter = "Text files|*.txt|All files|*.*" };
      if (ofd.ShowDialog(this) != DialogResult.OK) return;
      txtTranscript.Text = ofd.FileName;
      if (txtOut.Text == "")
        txtOut.Text = Path.Combine(Path.GetDirectoryName(ofd.FileName), Path.GetFileNameWithoutExtension(ofd.FileName));
    }

    private void btnOut_Click(object sender, EventArgs e) {
      using var sfd = new SaveFileDialog { OverwritePrompt = false };
      if (sfd.ShowDialog(this) != DialogResult.OK) return;
      txtOut.Text = Path.Combine(Path.GetDirectoryName(sfd.FileName), Path.GetFileNameWithoutExtension(sfd.FileName));
    }

    private void btnRun_Click(object sender, EventArgs e) {
      string bat = Path.Combine(AppContext.BaseDirectory, "run_aligner.bat");
      if (!File.Exists(bat)) { MessageBox.Show("run_aligner.bat must be in the same folder as this program."); return; }
      if (lstVideos.Items.Count == 0 || txtTranscript.Text == "" || txtOut.Text == "") { MessageBox.Show("Please choose videos, a transcript, and an output prefix."); return; }

      var psi = new ProcessStartInfo(bat) {
        WorkingDirectory = AppContext.BaseDirectory,
        UseShellExecute = false,
        CreateNoWindow = true,
        RedirectStandardOutput = true,
        RedirectStandardError = true,
        StandardOutputEncoding = Encoding.UTF8,
        StandardErrorEncoding = Encoding.UTF8,
      };
      psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";   // stream output live
      psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";

      psi.ArgumentList.Add("--video");
      foreach (string v in lstVideos.Items) psi.ArgumentList.Add(v);
      psi.ArgumentList.Add("--transcript"); psi.ArgumentList.Add(txtTranscript.Text);
      psi.ArgumentList.Add("--out"); psi.ArgumentList.Add(txtOut.Text);
      if (txtFirst.Text != "") { psi.ArgumentList.Add("--first-name"); psi.ArgumentList.Add(txtFirst.Text); }
      if (txtLast.Text != "") { psi.ArgumentList.Add("--last-name"); psi.ArgumentList.Add(txtLast.Text); }
      psi.ArgumentList.Add("--date"); psi.ArgumentList.Add(dtpDate.Value.ToString("MM/dd/yyyy"));

      txtLog.Clear();
      btnRun.Enabled = false;

      _proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
      _proc.OutputDataReceived += (s, ev) => Log(ev.Data);
      _proc.ErrorDataReceived += (s, ev) => Log(ev.Data);
      _proc.Exited += (s, ev) => Log($"\r\n[Done. Exit code {_proc.ExitCode}]");
      _proc.Start();
      _proc.BeginOutputReadLine();
      _proc.BeginErrorReadLine();
    }

    private void Log(string line) {
      if (line == null || IsDisposed) return;
      BeginInvoke(new Action(() =>
      {
        txtLog.AppendText(line + Environment.NewLine);
        if (_proc == null || _proc.HasExited) btnRun.Enabled = true;
      }));
    }

    private void MainForm_FormClosing(object sender, FormClosingEventArgs e) {
      try { if (_proc != null && !_proc.HasExited) Process.Start("taskkill", $"/PID {_proc.Id} /T /F"); } catch { }
    }
  }
}
