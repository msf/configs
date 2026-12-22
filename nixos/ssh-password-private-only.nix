# SSH: public keys from anywhere; passwords only from the tailnet and private
# LANs, so a freshly installed machine can still get in once it is on Tailscale
# or the local network, while password guessing from the internet is refused.
{ ... }:
{
  services.openssh.settings = {
    PasswordAuthentication = false;
    # With UsePAM, keyboard-interactive is a second path to the same password
    # prompt; it must be off too or PasswordAuthentication = false means nothing.
    KbdInteractiveAuthentication = false;
  };

  # Tailscale CGNAT (IPv4 and IPv6 ULA) plus RFC 1918 private ranges.
  services.openssh.extraConfig = ''
    Match Address 100.64.0.0/10,fd7a:115c:a1e0::/48,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16
      PasswordAuthentication yes
  '';
}
