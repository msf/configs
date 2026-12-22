{ pkgs, ... }:

# Replace macOS Remote Login (Apple OpenSSH 10.5, PAM, crypto/apple.conf) with
# Nix OpenSSH (10.6+, ML-DSA-44+Ed25519 host/user keys, PQ KEX, pubkey-only).
let
  sshdConfig = pkgs.writeText "sshd_config.nix" ''
    Port 22

    # Keep existing ed25519 host key to avoid known_hosts churn; add hybrid PQ.
    HostKey /etc/ssh/ssh_host_mldsa44_ed25519_key
    HostKey /etc/ssh/ssh_host_ed25519_key

    # Match ssh/common.conf PQ preference; skip Apple's /etc/ssh/crypto/apple.conf.
    KexAlgorithms sntrup761x25519-sha512,sntrup761x25519-sha512@openssh.com,mlkem768x25519-sha256,curve25519-sha256,curve25519-sha256@libssh.org
    Ciphers chacha20-poly1305@openssh.com,aes256-gcm@openssh.com,aes128-gcm@openssh.com
    MACs hmac-sha2-512-etm@openssh.com,hmac-sha2-256-etm@openssh.com

    # Keys only (Nix OpenSSH on Darwin is built without PAM).
    PubkeyAuthentication yes
    PubkeyAcceptedAlgorithms ssh-mldsa44-ed25519,ssh-ed25519,ecdsa-sha2-nistp384,ecdsa-sha2-nistp256,sk-ssh-ed25519@openssh.com,sk-ecdsa-sha2-nistp256@openssh.com
    AuthorizedKeysFile .ssh/authorized_keys
    PasswordAuthentication no
    KbdInteractiveAuthentication no
    PermitEmptyPasswords no
    PermitRootLogin no
    AllowUsers miguel

    AllowAgentForwarding yes
    AllowTcpForwarding yes
    X11Forwarding no
    AcceptEnv LANG LC_* TERM COLORTERM

    Subsystem sftp ${pkgs.openssh}/libexec/sftp-server
    PidFile /var/run/sshd-nix.pid
    ClientAliveInterval 60
    ClientAliveCountMax 3
  '';

  sshdWrapper = pkgs.writeShellScript "sshd-nix" ''
    set -euo pipefail
    umask 077
    mkdir -p /etc/ssh
    if [ ! -f /etc/ssh/ssh_host_ed25519_key ]; then
      ${pkgs.openssh}/bin/ssh-keygen -q -t ed25519 -N "" -f /etc/ssh/ssh_host_ed25519_key
    fi
    if [ ! -f /etc/ssh/ssh_host_mldsa44_ed25519_key ]; then
      ${pkgs.openssh}/bin/ssh-keygen -q -t mldsa44-ed25519 -N "" -f /etc/ssh/ssh_host_mldsa44_ed25519_key
    fi
    exec ${pkgs.openssh}/bin/sshd -D -e -f ${sshdConfig}
  '';
in
{
  # Disable Apple's built-in Remote Login daemon (com.openssh.sshd) on port 22.
  services.openssh.enable = false;

  environment.etc."ssh/sshd_config.nix".source = sshdConfig;

  launchd.daemons.openssh-nix.serviceConfig = {
    ProgramArguments = [ "${sshdWrapper}" ];
    RunAtLoad = true;
    KeepAlive = true;
    ThrottleInterval = 2;
    StandardOutPath = "/var/log/sshd-nix.log";
    StandardErrorPath = "/var/log/sshd-nix.log";
  };
}
