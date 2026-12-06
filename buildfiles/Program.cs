namespace AlignerWrapper {
  internal static class Program {
    [STAThread]
    private static void Main() {
      ApplicationConfiguration.Initialize();   // .NET 6+. On .NET Framework use the 3 lines below instead:
                                               // Application.EnableVisualStyles();
                                               // Application.SetCompatibleTextRenderingDefault(false);
      Application.Run(new MainForm());
    }
  }
}
