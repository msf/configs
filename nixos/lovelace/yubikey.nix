{ pkgs, ... }:

let
  # Upstream nixpkgs is still on 0.1.6; 0.2.0 adds PIV Slot 84 (P-384) and Slot 82 (ML-DSA-44+Ed25519).
  yubikey-agent-020 = pkgs.buildGoModule rec {
    pname = "yubikey-agent";
    version = "0.2.0";

    src = pkgs.fetchFromGitHub {
      owner = "FiloSottile";
      repo = "yubikey-agent";
      rev = "v${version}";
      hash = "sha256-YIIw2pqEoG1jZs9uQfhaXM5Tfj6aXTIrpQ4UrAbY/nY=";
    };

    vendorHash = "sha256-yPzy0r5ogxSE6A433OalqcGVuEvtLm+Vn2fRSXfWdk4=";

    buildInputs = [ (pkgs.lib.getDev pkgs.pcsclite) ];
    nativeBuildInputs = [ pkgs.pkg-config ];

    postPatch = ''
      substituteInPlace main.go --replace-fail "notify-send" "${pkgs.libnotify}/bin/notify-send"
    '';

    doCheck = false;
    subPackages = [ "." ];
    ldflags = [ "-s" "-w" "-X main.Version=${version}" ];

    postInstall = ''
      mkdir -p $out/lib/systemd/user
      substitute contrib/systemd/user/yubikey-agent.service $out/lib/systemd/user/yubikey-agent.service \
        --replace-fail "ExecStart=yubikey-agent" "ExecStart=$out/bin/yubikey-agent"
    '';
  };
in
{
  # Enables pcscd, installs systemd user unit (/run/user/%i/yubikey-agent/yubikey-agent.sock),
  # and sets SSH_AUTH_SOCK for local sessions.
  services.yubikey-agent = {
    enable = true;
    package = yubikey-agent-020;
  };

  programs.gnupg.agent.pinentryPackage = pkgs.pinentry-gnome3;
  programs.yubikey-manager.enable = true;
}
