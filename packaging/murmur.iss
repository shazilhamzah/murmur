#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{A29877C1-7A02-4009-90E0-85E0D77162B0}
AppName=Murmur
AppVersion={#AppVersion}
AppVerName=Murmur {#AppVersion}
AppPublisher=shazilhamzah
AppPublisherURL=https://github.com/shazilhamzah/murmur
AppSupportURL=https://github.com/shazilhamzah/murmur/issues
DefaultDirName={localappdata}\Programs\Murmur
DefaultGroupName=Murmur
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=Murmur-{#AppVersion}-setup-win64
SetupIconFile=..\murmur\assets\murmur.ico
UninstallDisplayIcon={app}\Murmur.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
AppMutex=Local\murmur-singleton
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop icon"
Name: "startup"; Description: "Start Murmur when I sign in"

[Files]
Source: "..\dist\Murmur\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Murmur"; Filename: "{app}\Murmur.exe"; Parameters: "--settings"
Name: "{autodesktop}\Murmur"; Filename: "{app}\Murmur.exe"; Parameters: "--settings"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "murmur"; ValueData: """{app}\Murmur.exe"""; Tasks: startup; Flags: uninsdeletevalue

[Run]
Filename: "{app}\Murmur.exe"; Parameters: "--settings"; Description: "Launch Murmur"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "{app}\Murmur.exe"; Parameters: "--uninstall"; Flags: runhidden waituntilterminated; RunOnceId: "MurmurCleanup"
Filename: "{sys}\taskkill.exe"; Parameters: "/IM Murmur.exe /F"; Flags: runhidden; RunOnceId: "KillMurmur"
