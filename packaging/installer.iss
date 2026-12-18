; Inno Setup recipe. Run through packaging/build.ps1.
[Setup]
AppId={{7C1E6E0B-3B0E-4B53-9A44-5C2B1E0D5A21}
AppName=Scan2Blend
AppVersion=1.1.0
AppPublisher=Scan2Blend
; Per user, so nobody needs an administrator password.
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\Scan2Blend
DisableProgramGroupPage=yes
DisableDirPage=auto
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
WizardStyle=modern
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\Scan2Blend.exe
OutputDir=..\dist
OutputBaseFilename=Scan2Blend-Setup
Compression=lzma2/normal
SolidCompression=yes
LZMANumBlockThreads=4
CloseApplications=yes

[Tasks]
Name: desktopicon; Description: "Put an icon on the desktop"

[InstallDelete]
; An update must not mix old and new files.
Type: filesandordirs; Name: "{app}\_internal"

[UninstallDelete]
; Blender leaves cache files next to our scripts.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\.build\dist\Scan2Blend\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Scan2Blend"; Filename: "{app}\Scan2Blend.exe"
Name: "{autodesktop}\Scan2Blend"; Filename: "{app}\Scan2Blend.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Scan2Blend.exe"; Description: "Open Scan2Blend"; Flags: nowait postinstall skipifsilent
