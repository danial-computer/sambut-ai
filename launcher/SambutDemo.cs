using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace SambutDemo {
  public sealed class MainForm : Form {
    const string Root = @"C:\College\GEMASTIK";
    readonly string Ai = Path.Combine(Root, @"submission-control\P5\repos\sambut-ai");
    readonly string Fe = Path.Combine(Root, @"submission-control\P5\repos\sambut-fe");
    readonly string DetectorPython = Path.Combine(Root, @"submission-control\P82\detector-venv\Scripts\python.exe");
    readonly string BackendPython = Path.Combine(Root, @"submission-control\P84\venv-backend-r0\Scripts\python.exe");
    readonly string LogDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "SAMBUT Demo", "logs");
    readonly Dictionary<string, Label> status = new Dictionary<string, Label>();
    readonly List<Process> owned = new List<Process>();
    Button startButton, rehearsalButton, architectureButton;

    public MainForm() {
      Text = "SAMBUT Demo"; Size = new Size(560, 510); StartPosition = FormStartPosition.CenterScreen; Font = new Font("Segoe UI", 10); BackColor = Color.White;
      var title = new Label { Text = "SAMBUT Demo", Font = new Font("Segoe UI Semibold", 20), AutoSize = true, Location = new Point(28, 22) }; Controls.Add(title);
      string[] rows = { "Detector", "Backend", "Frontend", "Model", "Camera permission" };
      for (int i=0;i<rows.Length;i++) { Controls.Add(new Label { Text=rows[i], AutoSize=true, Location=new Point(32,82+i*35) }); var value=new Label { Text="Belum diperiksa", AutoSize=true, ForeColor=Color.DimGray, Location=new Point(220,82+i*35) }; status[rows[i]]=value; Controls.Add(value); }
      startButton = MakeButton("Start SAMBUT", 30, 275, 150, StartClicked); Controls.Add(startButton);
      rehearsalButton = MakeButton("Latihan & Uji Isyarat", 195, 275, 315, RehearsalClicked); Controls.Add(rehearsalButton);
      architectureButton = MakeButton("Audit Kamera P8.7 (A/B)", 30, 330, 480, ArchitectureClicked); Controls.Add(architectureButton);
      Controls.Add(MakeButton("Camera Setup", 30, 385, 150, CameraSetup));
      Controls.Add(MakeButton("Stop SAMBUT", 195, 385, 150, delegate { StopOwned(); }));
      FormClosing += OnClosing;
      RefreshCameraPresence();
    }

    Button MakeButton(string text, int x, int y, int width, EventHandler handler) { var b=new Button { Text=text, Location=new Point(x,y), Size=new Size(width,42), FlatStyle=FlatStyle.System }; b.Click+=handler; return b; }
    void Set(string row, string value, bool ok) { if (InvokeRequired) { BeginInvoke(new Action<string,string,bool>(Set), row,value,ok); return; } status[row].Text=value; status[row].ForeColor=ok?Color.SeaGreen:Color.Firebrick; }
    void StartClicked(object sender, EventArgs e) { RunStackAction("normal"); }
    void RehearsalClicked(object sender, EventArgs e) { RunStackAction("rehearsal"); }
    void ArchitectureClicked(object sender, EventArgs e) { RunStackAction("architecture"); }
    void RunStackAction(string mode) { startButton.Enabled=false; rehearsalButton.Enabled=false; architectureButton.Enabled=false; Task.Run(async delegate { try { await StartStack(mode); } catch(Exception ex) { MessageBox.Show(ex.Message,"SAMBUT gagal",MessageBoxButtons.OK,MessageBoxIcon.Error); StopOwned(); } finally { BeginInvoke(new Action(delegate { startButton.Enabled=true; rehearsalButton.Enabled=true; architectureButton.Enabled=true; })); } }); }

    async Task StartStack(string mode) {
      Directory.CreateDirectory(LogDir);
      RequireBranch(Ai); RequireBranch(Fe);
      if (!File.Exists(Path.Combine(Ai,@"artifacts\sign-new-v9-yolo11n.pt"))) throw new Exception("Model detector tidak ditemukan.");
      if (!File.Exists(DetectorPython)) throw new Exception("Detector venv tidak ditemukan. Jalankan instalasi requirements-detector.txt.");
      if (!File.Exists(BackendPython)) throw new Exception("Backend-lite venv tidak ditemukan. Jalankan instalasi requirements-backend-r0.txt.");
      string npm=FindNpm();
      if (!Directory.Exists(Path.Combine(Fe,"node_modules"))) RunBlocking(npm,"ci",Fe,"npm-ci");
      if (!Directory.Exists(Path.Combine(Fe,".next"))) RunBlocking(npm,"run build",Fe,"frontend-build");
      bool detectorUp=IsHealthyP87Detector(), backendUp=IsHealthy("http://127.0.0.1:7860/ready"), frontendUp=IsHealthy(mode == "architecture" ? "http://127.0.0.1:3000/dev/sign-architecture" : "http://127.0.0.1:3000/staff");
      if (detectorUp || backendUp || frontendUp) {
        if (!(detectorUp && backendUp && frontendUp)) throw new Exception("Stack parsial terdeteksi. Gunakan Stop SAMBUT atau tutup proses pada port 7870/7860/3000.");
        Set("Detector","Siap (sudah berjalan)",true); Set("Backend","Siap (sudah berjalan)",true); Set("Frontend","Siap (sudah berjalan)",true); Set("Model","sign-new-v9-yolo11n-local",true);
      } else {
        string rehearsalDir=Path.Combine(Root,@"submission-control\P86\rehearsal-runs");
        string calibrationDir=Path.Combine(Root,@"submission-control\P86\calibration-runs");
        var detectorEnv=new Dictionary<string,string>{{"SAMBUT_DEV_DIAGNOSTICS","1"},{"SAMBUT_REHEARSAL_DIR",rehearsalDir},{"SAMBUT_CALIBRATION_UNLOCKED","1"},{"SAMBUT_CALIBRATION_DIR",calibrationDir}};
        StartOwned(DetectorPython,"-m uvicorn detector_service.main:app --host 127.0.0.1 --port 7870",Ai,"detector",detectorEnv); Set("Detector","Memulai...",false);
        await WaitJson("http://127.0.0.1:7870/health","\"temporal_rule\"",90); Set("Detector","Siap",true); Set("Model","sign-new-v9-yolo11n-local",true);
        var backendEnv=new Dictionary<string,string>{{"SAMBUT_DETECTOR_URL","http://127.0.0.1:7870"},{"SAMBUT_LOCAL_DEMO","1"}};
        StartOwned(BackendPython,"-m uvicorn api.main:app --host 127.0.0.1 --port 7860",Ai,"backend",backendEnv); Set("Backend","Memulai...",false);
        await WaitJson("http://127.0.0.1:7860/ready","\"ready\":true",60); Set("Backend","Siap",true);
        StartOwned(npm,"run start -- -p 3000",Fe,"frontend",new Dictionary<string,string>{{"NEXT_PUBLIC_SAMBUT_API_URL","http://127.0.0.1:7860"},{"NEXT_PUBLIC_DETECTOR_URL","http://127.0.0.1:7870"}}); Set("Frontend","Memulai...",false);
        await WaitText("http://127.0.0.1:3000/staff",60); Set("Frontend","Siap",true);
      }
      if (mode == "rehearsal") { OpenChrome("http://127.0.0.1:3000/dev/sign-rehearsal?guided=1"); RefreshCameraPresence(); return; }
      if (mode == "architecture") { OpenChrome("http://127.0.0.1:3000/dev/sign-architecture"); RefreshCameraPresence(); return; }
      var created=Post("http://127.0.0.1:7860/api/v1/sessions","{}");
      var json=new JavaScriptSerializer(); var session=json.Deserialize<Dictionary<string,object>>(created);
      string sid=(string)session["session_id"], staff=(string)session["staff_token"], code=(string)session["join_code"];
      string boot=Post("http://127.0.0.1:7860/api/v1/local-demo/bootstrap",json.Serialize(new Dictionary<string,string>{{"session_id",sid},{"staff_token",staff}}));
      string nonce=(string)json.Deserialize<Dictionary<string,object>>(boot)["nonce"];
      string staffUrl="http://127.0.0.1:3000/staff?bootstrap="+Uri.EscapeDataString(nonce);
      string userUrl="http://127.0.0.1:3000/user?session="+Uri.EscapeDataString(sid)+"&code="+Uri.EscapeDataString(code);
      OpenChrome(staffUrl,userUrl);
      RefreshCameraPresence();
    }

    void RequireBranch(string repo) { var p=RunCapture("git","branch --show-current",repo); if (p.Trim()!="alven/p88-final-release-lock") throw new Exception("Branch salah: "+repo+" = "+p.Trim()); }
    void OpenChrome(params string[] urls) { string chrome=FindChrome(); string chromeProfile=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"SAMBUT Demo","chrome-profile"); Directory.CreateDirectory(chromeProfile); var quoted=new StringBuilder(); foreach(var url in urls) quoted.Append(" \"").Append(url).Append("\""); Process.Start(chrome,"--user-data-dir=\""+chromeProfile+"\" --no-first-run --disable-session-crashed-bubble --new-window"+quoted.ToString()); }
    Process StartOwned(string file,string args,string cwd,string name,Dictionary<string,string> env) { string stamp=DateTime.Now.ToString("yyyyMMdd-HHmmss"); var psi=new ProcessStartInfo(file,args){WorkingDirectory=cwd,UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true}; if(env!=null) foreach(var kv in env) psi.EnvironmentVariables[kv.Key]=kv.Value; var p=new Process{StartInfo=psi}; var log=Path.Combine(LogDir,stamp+"-"+name+".log"); p.OutputDataReceived+=(s,e)=>{if(e.Data!=null) File.AppendAllText(log,e.Data+Environment.NewLine);}; p.ErrorDataReceived+=(s,e)=>{if(e.Data!=null) File.AppendAllText(log,e.Data+Environment.NewLine);}; p.Start(); p.BeginOutputReadLine(); p.BeginErrorReadLine(); lock(owned) owned.Add(p); return p; }
    void RunBlocking(string file,string args,string cwd,string name) { var p=StartOwned(file,args,cwd,name,null); p.WaitForExit(); if(p.ExitCode!=0) throw new Exception(name+" gagal. Lihat log."); lock(owned) owned.Remove(p); }
    string RunCapture(string file,string args,string cwd) { var psi=new ProcessStartInfo(file,args){WorkingDirectory=cwd,UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true}; using(var p=Process.Start(psi)){string x=p.StandardOutput.ReadToEnd();p.WaitForExit();return x;} }
    async Task WaitJson(string url,string expected,int seconds) { for(int i=0;i<seconds*2;i++){try{if(Get(url).Contains(expected))return;}catch{} await Task.Delay(500);} throw new Exception("Health timeout: "+url); }
    async Task WaitText(string url,int seconds) { for(int i=0;i<seconds*2;i++){try{Get(url);return;}catch{} await Task.Delay(500);} throw new Exception("Frontend timeout."); }
    bool IsHealthy(string url){try{Get(url);return true;}catch{return false;}}
    bool IsHealthyP87Detector(){try{return Get("http://127.0.0.1:7870/health").Contains("\"temporal_rule\"");}catch{return false;}}
    string Get(string url){using(var wc=new WebClient()){wc.Encoding=Encoding.UTF8;return wc.DownloadString(url);}}
    string Post(string url,string body){var req=(HttpWebRequest)WebRequest.Create(url);req.Method="POST";req.ContentType="application/json";byte[] data=Encoding.UTF8.GetBytes(body);using(var s=req.GetRequestStream())s.Write(data,0,data.Length);using(var res=req.GetResponse())using(var sr=new StreamReader(res.GetResponseStream()))return sr.ReadToEnd();}
    string FindChrome(){string[] paths={Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),@"Google\Chrome\Application\chrome.exe"),Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),@"Google\Chrome\Application\chrome.exe")};foreach(var p in paths)if(File.Exists(p))return p;return "msedge.exe";}
    string FindNpm(){string[] paths={@"C:\Program Files\nodejs\npm.cmd",@"C:\Program Files (x86)\nodejs\npm.cmd"};foreach(var p in paths)if(File.Exists(p))return p;return "npm.cmd";}
    void CameraSetup(object sender,EventArgs e){Process.Start("ms-settings:privacy-webcam");try{Process.Start(FindChrome(),"chrome://settings/content/camera");}catch{}MessageBox.Show("1. Camera access ON\n2. Let apps access your camera ON\n3. Let desktop apps access your camera ON\n4. Pilih Logitech C270 di Chrome\n5. Tutup Camo, Zoom, OBS jika memegang kamera\n6. Coba lagi.","Camera Setup");RefreshCameraPresence();}
    void RefreshCameraPresence(){try{string output=RunCapture("pnputil","/enum-devices /class Camera",Root);bool found=output.IndexOf("C270",StringComparison.OrdinalIgnoreCase)>=0;Set("Camera permission",found?"C270 DETECTED; izin belum terbukti":"C270 NOT DETECTED",found);}catch{Set("Camera permission","Tidak dapat diperiksa",false);}}
    void StopOwned(){lock(owned){foreach(var p in owned){try{if(!p.HasExited)Process.Start(new ProcessStartInfo("taskkill","/PID "+p.Id+" /T /F"){UseShellExecute=false,CreateNoWindow=true}).WaitForExit();}catch{}}owned.Clear();}Set("Detector","Berhenti",false);Set("Backend","Berhenti",false);Set("Frontend","Berhenti",false);}
    void OnClosing(object sender,FormClosingEventArgs e){if(owned.Count>0&&MessageBox.Show("Hentikan layanan SAMBUT yang dimulai launcher?","SAMBUT Demo",MessageBoxButtons.YesNo)==DialogResult.Yes)StopOwned();}
    [STAThread] public static void Main(){ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;Application.EnableVisualStyles();Application.Run(new MainForm());}
  }
}
