{ ... }:

# Homebrew packages through the existing /opt/homebrew installation.
#
# Installed manually before this configuration, adopted as-is and not
# re-declared (Homebrew refuses to overwrite an existing app):
#   Firefox, Google Chrome, Bitwarden, Claude, Tailscale, Telegram, Kindle
{
  homebrew = {
    enable = true;
    onActivation = {
      autoUpdate = false;
      upgrade = false;
      # Never remove apps that are not listed here.
      cleanup = "none";
    };

    brews = [
      # GNU timeout etc.; shell PATH already lists opt/coreutils/libexec/gnubin.
      "coreutils"
      "ffmpeg"
      "glances" # Pinned nixpkgs version depends on insecure python-jose.
      "go"
      "mise"
      "pgcli"
      "yubikey-agent" # Upstream nixpkgs-unstable is still on 0.1.6; 0.2.0 adds PIV Slot 84/82 (P-384 + ML-DSA-44).
      "yt-dlp"
    ];

    casks = [
      "1password"
      # Antigravity CLI (`agy`). The cask disables its self-updater and
      # onActivation.upgrade is false, so run `brew upgrade --cask antigravity-cli`.
      "antigravity-cli"
      "discord"
      "ghostty"
      "gimp"
      "iina"
      "kitty"
      "localsend"
      "obsidian"
      # Docker runtime and the `dev` Linux machine. Updates itself (Sparkle);
      # brew's recorded version lags, which is expected for auto_updates casks.
      "orbstack"
      "rectangle"
      "slack"
      "spotify"
      "stats"
      "visual-studio-code"
    ];
  };
}
