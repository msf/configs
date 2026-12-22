{ ... }:

{
  imports = [
    ./packages.nix
    ./homebrew.nix
    ./defaults.nix
    ./sshd.nix
    ./wiki-sync.nix
  ];

  nixpkgs.hostPlatform = "aarch64-darwin";

  # Without HostName, the shell prompt shows a DHCP-derived name.
  networking.hostName = "liskov";
  networking.localHostName = "liskov";
  networking.computerName = "liskov";

  # DNS applies to every Wi-Fi SSID and this wired adapter, not the Tailscale service.
  networking.knownNetworkServices = [ "Wi-Fi" "USB 10/100/1000 LAN" ];
  networking.dns = [
    "1.1.1.1"
    "8.8.4.4"
    "2606:4700:4700::1111"
    "2001:4860:4860::8844"
  ];

  system.primaryUser = "miguel";
  users.users.miguel.home = "/Users/miguel";

  nix.settings = {
    experimental-features = [ "nix-command" "flakes" ];
    trusted-users = [ "@admin" ];
  };
  nix.gc = {
    automatic = true;
    options = "--delete-older-than 30d";
  };
  nix.optimise.automatic = true;

  # /etc/zshrc with Nix paths. ~/.zshrc (from this repo) guards its own compinit.
  programs.zsh.enable = true;

  # Touch ID for sudo, also inside tmux.
  security.pam.services.sudo_local = {
    touchIdAuth = true;
    reattach = true;
  };

  # Read `darwin-rebuild changelog` before changing this.
  system.stateVersion = 6;
}
