namespace AlignerWrapper {
  partial class MainForm {
    private System.ComponentModel.IContainer components = null;

    protected override void Dispose(bool disposing) {
      if (disposing && components != null) components.Dispose();
      base.Dispose(disposing);
    }

    private void InitializeComponent() {
      System.ComponentModel.ComponentResourceManager resources = new System.ComponentModel.ComponentResourceManager(typeof(MainForm));
      lblVideos = new Label();
      lstVideos = new ListBox();
      btnAddVideos = new Button();
      btnClearVideos = new Button();
      lblTranscript = new Label();
      txtTranscript = new TextBox();
      btnTranscript = new Button();
      lblOut = new Label();
      txtOut = new TextBox();
      btnOut = new Button();
      lblFirst = new Label();
      txtFirst = new TextBox();
      lblLast = new Label();
      txtLast = new TextBox();
      lblDate = new Label();
      dtpDate = new DateTimePicker();
      btnRun = new Button();
      txtLog = new TextBox();
      SuspendLayout();
      // 
      // lblVideos
      // 
      lblVideos.AutoSize = true;
      lblVideos.Location = new Point(12, 12);
      lblVideos.Name = "lblVideos";
      lblVideos.Size = new Size(97, 15);
      lblVideos.TabIndex = 0;
      lblVideos.Text = "Videos (in order):";
      // 
      // lstVideos
      // 
      lstVideos.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
      lstVideos.HorizontalScrollbar = true;
      lstVideos.IntegralHeight = false;
      lstVideos.Location = new Point(12, 32);
      lstVideos.Name = "lstVideos";
      lstVideos.Size = new Size(660, 90);
      lstVideos.TabIndex = 1;
      // 
      // btnAddVideos
      // 
      btnAddVideos.Anchor = AnchorStyles.Top | AnchorStyles.Right;
      btnAddVideos.Location = new Point(680, 32);
      btnAddVideos.Name = "btnAddVideos";
      btnAddVideos.Size = new Size(100, 27);
      btnAddVideos.TabIndex = 2;
      btnAddVideos.Text = "Add...";
      btnAddVideos.Click += btnAddVideos_Click;
      // 
      // btnClearVideos
      // 
      btnClearVideos.Anchor = AnchorStyles.Top | AnchorStyles.Right;
      btnClearVideos.Location = new Point(680, 65);
      btnClearVideos.Name = "btnClearVideos";
      btnClearVideos.Size = new Size(100, 27);
      btnClearVideos.TabIndex = 3;
      btnClearVideos.Text = "Clear";
      btnClearVideos.Click += btnClearVideos_Click;
      // 
      // lblTranscript
      // 
      lblTranscript.AutoSize = true;
      lblTranscript.Location = new Point(12, 136);
      lblTranscript.Name = "lblTranscript";
      lblTranscript.Size = new Size(62, 15);
      lblTranscript.TabIndex = 4;
      lblTranscript.Text = "Transcript:";
      // 
      // txtTranscript
      // 
      txtTranscript.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
      txtTranscript.Location = new Point(100, 133);
      txtTranscript.Name = "txtTranscript";
      txtTranscript.Size = new Size(572, 23);
      txtTranscript.TabIndex = 5;
      // 
      // btnTranscript
      // 
      btnTranscript.Anchor = AnchorStyles.Top | AnchorStyles.Right;
      btnTranscript.Location = new Point(680, 132);
      btnTranscript.Name = "btnTranscript";
      btnTranscript.Size = new Size(100, 27);
      btnTranscript.TabIndex = 6;
      btnTranscript.Text = "Browse...";
      btnTranscript.Click += btnTranscript_Click;
      // 
      // lblOut
      // 
      lblOut.AutoSize = true;
      lblOut.Location = new Point(12, 169);
      lblOut.Name = "lblOut";
      lblOut.Size = new Size(80, 15);
      lblOut.TabIndex = 7;
      lblOut.Text = "Output prefix:";
      // 
      // txtOut
      // 
      txtOut.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
      txtOut.Location = new Point(100, 166);
      txtOut.Name = "txtOut";
      txtOut.Size = new Size(572, 23);
      txtOut.TabIndex = 8;
      // 
      // btnOut
      // 
      btnOut.Anchor = AnchorStyles.Top | AnchorStyles.Right;
      btnOut.Location = new Point(680, 165);
      btnOut.Name = "btnOut";
      btnOut.Size = new Size(100, 27);
      btnOut.TabIndex = 9;
      btnOut.Text = "Browse...";
      btnOut.Click += btnOut_Click;
      // 
      // lblFirst
      // 
      lblFirst.AutoSize = true;
      lblFirst.Location = new Point(12, 205);
      lblFirst.Name = "lblFirst";
      lblFirst.Size = new Size(65, 15);
      lblFirst.TabIndex = 10;
      lblFirst.Text = "First name:";
      // 
      // txtFirst
      // 
      txtFirst.Location = new Point(80, 202);
      txtFirst.Name = "txtFirst";
      txtFirst.Size = new Size(130, 23);
      txtFirst.TabIndex = 11;
      // 
      // lblLast
      // 
      lblLast.AutoSize = true;
      lblLast.Location = new Point(225, 205);
      lblLast.Name = "lblLast";
      lblLast.Size = new Size(64, 15);
      lblLast.TabIndex = 12;
      lblLast.Text = "Last name:";
      // 
      // txtLast
      // 
      txtLast.Location = new Point(295, 202);
      txtLast.Name = "txtLast";
      txtLast.Size = new Size(130, 23);
      txtLast.TabIndex = 13;
      // 
      // lblDate
      // 
      lblDate.AutoSize = true;
      lblDate.Location = new Point(440, 205);
      lblDate.Name = "lblDate";
      lblDate.Size = new Size(34, 15);
      lblDate.TabIndex = 14;
      lblDate.Text = "Date:";
      // 
      // dtpDate
      // 
      dtpDate.CustomFormat = "MM/dd/yyyy";
      dtpDate.Format = DateTimePickerFormat.Custom;
      dtpDate.Location = new Point(480, 202);
      dtpDate.Name = "dtpDate";
      dtpDate.Size = new Size(110, 23);
      dtpDate.TabIndex = 15;
      // 
      // btnRun
      // 
      btnRun.Location = new Point(12, 240);
      btnRun.Name = "btnRun";
      btnRun.Size = new Size(120, 32);
      btnRun.TabIndex = 16;
      btnRun.Text = "Run";
      btnRun.Click += btnRun_Click;
      // 
      // txtLog
      // 
      txtLog.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
      txtLog.BackColor = Color.FromArgb(30, 30, 30);
      txtLog.Font = new Font("Consolas", 9F);
      txtLog.ForeColor = Color.Gainsboro;
      txtLog.Location = new Point(12, 282);
      txtLog.MaxLength = int.MaxValue;
      txtLog.Multiline = true;
      txtLog.Name = "txtLog";
      txtLog.ReadOnly = true;
      txtLog.ScrollBars = ScrollBars.Both;
      txtLog.Size = new Size(768, 296);
      txtLog.TabIndex = 17;
      txtLog.WordWrap = false;
      // 
      // MainForm
      // 
      AutoScaleDimensions = new SizeF(7F, 15F);
      AutoScaleMode = AutoScaleMode.Font;
      ClientSize = new Size(792, 590);
      Controls.Add(lblVideos);
      Controls.Add(lstVideos);
      Controls.Add(btnAddVideos);
      Controls.Add(btnClearVideos);
      Controls.Add(lblTranscript);
      Controls.Add(txtTranscript);
      Controls.Add(btnTranscript);
      Controls.Add(lblOut);
      Controls.Add(txtOut);
      Controls.Add(btnOut);
      Controls.Add(lblFirst);
      Controls.Add(txtFirst);
      Controls.Add(lblLast);
      Controls.Add(txtLast);
      Controls.Add(lblDate);
      Controls.Add(dtpDate);
      Controls.Add(btnRun);
      Controls.Add(txtLog);
      Icon = (Icon)resources.GetObject("$this.Icon");
      MinimumSize = new Size(650, 450);
      Name = "MainForm";
      Text = "Cabbage Cue";
      FormClosing += MainForm_FormClosing;
      ResumeLayout(false);
      PerformLayout();
    }

    private System.Windows.Forms.Label lblVideos, lblTranscript, lblOut, lblFirst, lblLast, lblDate;
    private System.Windows.Forms.ListBox lstVideos;
    private System.Windows.Forms.TextBox txtTranscript, txtOut, txtFirst, txtLast, txtLog;
    private System.Windows.Forms.Button btnAddVideos, btnClearVideos, btnTranscript, btnOut, btnRun;
    private System.Windows.Forms.DateTimePicker dtpDate;
  }
}
