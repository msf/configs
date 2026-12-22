# Edit this configuration file to define what should be installed on
# your system. Help is available in the configuration.nix(5) man page, on
# https://search.nixos.org/options and in the NixOS manual (`nixos-help`).

{ config, lib, pkgs, ... }:

{
  imports =
    [ # Include the results of the hardware scan.
      ./x99-hw-config.nix
      ./ssh-password-private-only.nix
    ];
  nixpkgs.config.allowUnfree = true;

  # Use the systemd-boot EFI boot loader.
  boot.loader.systemd-boot.enable = true;
  boot.loader.systemd-boot.configurationLimit = 10;
  boot.loader.efi.canTouchEfiVariables = true;

  # Set your time zone.
  time.timeZone = "UTC";

  # Configure network proxy if necessary
  # networking.proxy.default = "http://user:password@proxy:port/";
  # networking.proxy.noProxy = "127.0.0.1,localhost,internal.domain";
  networking.nameservers = [ "8.8.8.8" "1.1.1.1"];

  networking.extraHosts =
  ''
  100.119.216.56  hopper-tail
  '';

  # Open ports in the firewall.
  # syncthing -> 22000,21027
  networking.firewall.allowedTCPPorts = [ 22  5001 22000 21027];
  networking.firewall.allowedUDPPorts = [ 5001 5002 22000 21027];
  networking.firewall.allowPing = true;
  # Or disable the firewall altogether.
  networking.firewall.enable = false;

  # Select internationalisation properties.
  i18n.defaultLocale = "en_US.UTF-8";
  console = {
    #font = "Lat2-Terminus16";
    #keyMap = "us";
    useXkbConfig = true; # use xkb.options in tty.
  };


  # List packages installed in system profile. To search, run:
  environment = {
     variables = {
       EDITOR = "vim";
     };
     systemPackages = with pkgs; [
       atop
       awscli
       btrfs-progs
       docker
       file
       firefox
       fwupd
       gcc
       git
       gnumake
       go
       hdparm
       htop
       iotop
       keychain
       kitty
       lm_sensors
       lshw
       lsof
       lxappearance
       mbuffer
       ncdu
       neovim
       parted
       pciutils
       podman
       powertop
       python3
       rclone
       restic
       sanoid
       smartmontools
       syncthing
       sysstat
       tmux
       tree
       unzip
       vim
       weechat
       wget
       xfsprogs
       zfstools
       zsh
       zstd
     ];
   pathsToLink = [ "/libexec" ];
  };

  powerManagement.cpuFreqGovernor = "performance";

  users.defaultUserShell = pkgs.zsh;
  programs.zsh.enable = true;

  security.pam.loginLimits = [
    {
      domain = "*";
      type = "hard";
      item = "nofile";
      value = "65535";
    }
    {
      domain = "*";
      type = "hard";
      item = "nproc";
      value = "1049600";
    }
  ];

  fonts = {
    fontDir.enable = true;
    enableGhostscriptFonts = true;
    packages = with pkgs; [
      google-fonts
      inconsolata
      liberation_ttf
      powerline-fonts
      source-code-pro
      terminus_font
      ttf_bitstream_vera
    ];
  };

  # List services that you want to enable:

  # Enable the OpenSSH daemon.
  services.openssh = {
    enable = true;
    settings.PermitRootLogin = "prohibit-password";
  };
  users.users.root.openssh.authorizedKeys.keys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMi8xVr7C/qB+DGIGa07Hm9uv0pTKZ8qbX8DywAteaXP root@hopper" ];

  services.timesyncd.enable = true;
  services.zfs.autoScrub.enable = true;
  services.zfs.autoSnapshot = {
    enable = true;
    monthly = 4;  # default is 12
    weekly = 4;
    daily = 4;  # default is 7
    hourly = 4; # default is 24
    frequent = 4;
  };

  services.syncthing = {
    enable = false;
    user = "miguel";
    dataDir = "/media/simple/syncthing/";
    configDir = "/home/miguel/.config/syncthing";
    openDefaultPorts = true;
    systemService = true;
  };

  services.fwupd.enable = true;
  services.tailscale.enable = true;

  # Terminfo for every terminal in nixpkgs (kitty, ghostty, ...), so ssh from
  # any of them gets working line editing.
  environment.enableAllTerminfo = true;

  # Enable the X11 windowing system.
  services.displayManager.defaultSession = "none+i3";
  services.xserver = {
    enable = true;
    xkb.layout = "us";
    xkb.options = "eurosign:e ctrl:nocaps";


    windowManager.i3 = {
        enable = true;
        extraPackages = with pkgs; [
            dmenu
            i3status
            i3lock
            i3blocks
        ];
    };
  };


  # Enable CUPS to print documents.
  # services.printing.enable = true;

  # Enable sound.
  # hardware.pulseaudio.enable = true;
  # OR
  services.pipewire = {
    enable = true;
    pulse.enable = true;
  };

  # Enable touchpad support (enabled default in most desktopManager).
  services.libinput.enable = true;

  # Define a user account. Don't forget to set a password with 'passwd'.
  users.users.miguel = {
    isNormalUser = true;
    extraGroups = [ "wheel" "docker" "podman" "storage"]; # Enable 'sudo' for the user.
    uid = 1000;
    shell = "/run/current-system/sw/bin/zsh";
    openssh.authorizedKeys.keys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIeH/MddmSVsqKwTR8ys07HMW/DDDAYdsm9/lYM6hd1X miguel.filipe@2020" "ecdsa-sha2-nistp384 AAAAE2VjZHNhLXNoYTItbmlzdHAzODQAAAAIbmlzdHAzODQAAABhBOoaA7cVPsWwuOL1eVS39aLhpbxqj20IMi3QNtSif0KS+riBmVLSCh+p7F1Rx9nkzPLnwPk/mXGxIK8S/CpS+mW3xp8LWB+Qs2VSJcnU2C+HwHJY0XniUqxc+7WUVQiP7g== miguel@fw13-tpm" "ecdsa-sha2-nistp384 AAAAE2VjZHNhLXNoYTItbmlzdHAzODQAAAAIbmlzdHAzODQAAABhBB4N8lUq/ML6yHIy+T4y/1ewIKASpiDOFEyfuK6h91LW2zDijGFdesJZKEpSSYte/RQbrtj38aFmViyROPbS2+PEDlk8TCSaTgna/B5w+O6y4OZihJkDYYf8ACxza2hK5w== miguel@yubikey5c-nano-41164733" "ecdsa-sha2-nistp384 AAAAE2VjZHNhLXNoYTItbmlzdHAzODQAAAAIbmlzdHAzODQAAABhBPpvIcSkdFmE7KtW1UXOvVPnwuF0qt+FUvDz0qQklUhgA2tE5D0bzi2tNmRMzKf23anPLkMgBDy5IPPp7Cdm2Wy+7tNfmOs53N6X0Bkf+MK1lCgrixgLb/ynCXut6+b4wQ== miguel@yubikey5-nfc-40334404" "ecdsa-sha2-nistp384 AAAAE2VjZHNhLXNoYTItbmlzdHAzODQAAAAIbmlzdHAzODQAAABhBFSdfMiFZAGLgrAq8wjE7sccrePHkn/2MIoHAkvI6Jj0mdHGRQkbj/U9vV7briOGNFhz+SpQXITswtKq7afSQ1Gxi6LMh5Rxm/T+SMHmvSdVCKQh0hdrjt6+6faBbhCXGw== miguel@yubikey4-5673875" "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAACAQDCZsY3qNOZP4uL+baYJ+B2lc6SEYWnJeKKPhwZ7azhO/RleAb3SsZ7452ktvCY1YE2fAsHwgHYrZEAXj8sD1DoDUMUWael2MAAzTdnPJWriINO5QeZ1WrSLaFHb5eQ4fUMpidCmFOnEWOl9MUopeTrOgLElKoAaq9mWQvBo3VtRXH4bk4/dkCWhYuI8rpXk9w+oNhTgFr9NumSnRIFDwKazNwZFjNxt0actwKanebg7lDQabTCGc3CuU59YGiYjQmgBpvb7mkQJi5grGdCg0uFeee2NlsSBUmmxBG+OLgrtjFXpbcm2H3IgBxQRRUnN2dho2sZW2c7tV4queKmSVsEtyEQcSpc5NQZrIFE6tVEeXHhfxFtGe2qmEgX6Zmh+/TgrGTJWocsQvvuRaCrJ5jTQkYHl/9rgIoSBc5NtUL/duVlA4DzvUOUsjDyU00WaTAHB0pm767ZICyN+7Zkb3o934+hreYzMszvL60sit1V4y8ORLplUJvGhkNHrljOrtp2VVtluWEPxJLENbiiUMDB6PqQI8c4vEx4BVvFeWaPJcAZLc2y9ZX5w8R6fl2f5VWXiGbjJl4xfTquSWa3YbC//x12KFyOvMzQCctCX6fgvgEg9oGig9Xg3fEoN/R26JBjbKbCeZI5UWSIOZrrTEo50icUsUR6AweIVQ1q2IV5NQ== miguel.filipe@gmail.com" ];
  };

  # OpenClaw bolotas user — system service account for agent operations
  users.users.bolotas = {
    isNormalUser = true;
    extraGroups = [ "docker" "podman" "storage"];
    uid = 1001;
    shell = pkgs.bash;
    openssh.authorizedKeys.keys = [
      # bolotas@hopper — main OpenClaw instance key
      "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJdGdApimRlIAcCetxpY2eZc9Ji7NIkmOn+HKOs8boPY bolotas@hopper"
    ];
  };

  # Sudo rules for bolotas — disk management and ZFS operations only
  # Read-only: lsblk, parted (print), smartctl, zpool/zfs status
  # Write: zpool create/destroy/add/remove, smartctl tests, blkdiscard
  security.sudo.extraRules = [
    {
      users = [ "bolotas" ];
      commands = [
        # Disk discovery (read-only)
        { command = "/run/current-system/sw/bin/lsblk"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/fdisk"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/parted"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/lshw"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/smartctl"; options = [ "NOPASSWD" ]; }

        # ZFS operations (pool create, add, destroy, import, export)
        { command = "/run/current-system/sw/bin/zpool"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/zfs"; options = [ "NOPASSWD" ]; }

        # Disk prep for ZFS (wipesig, discard)
        { command = "/run/current-system/sw/bin/wipefs"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/blkdiscard"; options = [ "NOPASSWD" ]; }

        # Mount/umount for verification
        { command = "/run/current-system/sw/bin/mount"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/umount"; options = [ "NOPASSWD" ]; }

        { command = "/run/current-system/sw/bin/btrfs"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/btrfsck"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/btrfstune"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/mkfs.btrfs"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/xfs_repair"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/e2fsck"; options = [ "NOPASSWD" ]; }
        { command = "/run/current-system/sw/bin/fsck"; options = [ "NOPASSWD" ]; }
      ];
    }
  ];

  users.groups.storage = {};

  system.activationScripts.salvage-dir = ''
  mkdir -p /media/salvage
  chmod 2775 /media/salvage
  chown root:storage /media/salvage
'';

  fileSystems."/media/salvage" = {
    device = "LABEL=salvage";
    fsType = "btrfs";
    options = [
      "compress=zstd:1"
      "noatime"
      "nofail"                          # Boot continues if mount fails
      "degraded"                        # mount even with missing drives
    ];
  };


  # Some programs need SUID wrappers, can be configured further or are
  # started in user sessions.
  # programs.mtr.enable = true;
  # programs.gnupg.agent = {
  #   enable = true;
  #   enableSSHSupport = true;
  # };

  # Copy the NixOS configuration file and link it from the resulting system
  # (/run/current-system/configuration.nix). This is useful in case you
  # accidentally delete configuration.nix.
  system.copySystemConfiguration = true;

  # This option defines the first version of NixOS you have installed on this particular machine,
  # and is used to maintain compatibility with application data (e.g. databases) created on older NixOS versions.
  #
  # Most users should NEVER change this value after the initial install, for any reason,
  # even if you've upgraded your system to a new NixOS release.
  #
  # This value does NOT affect the Nixpkgs version your packages and OS are pulled from,
  # so changing it will NOT upgrade your system - see https://nixos.org/manual/nixos/stable/#sec-upgrading for how
  # to actually do that.
  #
  # This value being lower than the current NixOS release does NOT mean your system is
  # out of date, out of support, or vulnerable.
  #
  # Do NOT change this value unless you have manually inspected all the changes it would make to your configuration,
  # and migrated your data accordingly.
  #
  # For more information, see `man configuration.nix` or https://nixos.org/manual/nixos/stable/options#opt-system.stateVersion .
  system.stateVersion = "25.11"; # Did you read the comment?

  system.autoUpgrade.enable = true;  # incremental updates are good
  system.autoUpgrade.allowReboot = false;  # not that crazy

  # Clean up packages after a while
  nix.gc = {
    automatic = true;
    dates = "weekly UTC";
    options = "--delete-older-than 14d";
  };


  # servers/services inside containers
  environment.etc = {
    "telegraf/telegraf.conf" = {
      mode = "0440";
      text = ''
        [global_tags]
        [agent]
          interval = "10s"
          round_interval = true
          metric_batch_size = 1000
          metric_buffer_limit = 10000
          collection_jitter = "0s"
          flush_interval = "10s"
          flush_jitter = "0s"
          precision = ""
          hostname = "x99"
          omit_hostname = false
        [[outputs.influxdb_v2]]
          urls = ["http://hopper-tail:8086"]
	  token = "6fm31K9UVWC2o0oADBWg_broHVpdV9egDoj51mMGy-pYvRNAPBB475qjWRTb-8N66mTOsXbeQcM8YVvzwxrLNw=="
          organization = "casa"
          bucket = "alfeizerao"
        [[inputs.cpu]]
          percpu = true
          totalcpu = true
          collect_cpu_time = false
          report_active = false
        [[inputs.disk]]
          ignore_fs = ["tmpfs", "devtmpfs", "devfs", "iso9660", "overlay", "aufs", "squashfs"]
        [[inputs.diskio]]
        [[inputs.kernel]]
        [[inputs.mem]]
        [[inputs.processes]]
        [[inputs.swap]]
        [[inputs.system]]
        [[inputs.zfs]]
          poolMetrics = true
        [[inputs.sensors]]
      '';
    };
  };

  # This is required by podman to run containers in rootless mode.
  security.unprivilegedUsernsClone = config.virtualisation.containers.enable;

  virtualisation = {
    podman = {
      enable = true;
      extraPackages = [ pkgs.zfs ];
      dockerCompat = true;
      defaultNetwork.settings.dns_enabled = true;
    };
    containers.enable = true;
    containers.storage.settings = {
      storage = {
        driver = "";
        runroot = "/run/containers/storage";
        graphroot = "/var/lib/containers/storage";
      };
    };

    oci-containers = {
      backend = "podman";
      containers = {
        telegraf = {
          image = "telegraf:1.17-alpine";
          extraOptions = ["--network=host"];
          volumes = [
             "/:/hostfs:ro"
             "/etc:/hostfs/etc:ro"
             "/proc:/hostfs/proc:ro"
             "/sys:/hostfs/sys:ro"
             "/var/run/utmp:/var/run/utmp:ro"
             "/etc/telegraf/telegraf.conf:/etc/telegraf/telegraf.conf:ro"
          ];
          environment = {
            HOST_ETC = "/hostfs/etc";
            HOST_PROC = "/hostfs/proc";
            HOST_SYS = "/hostfs/sys";
            HOST_MOUNT_PREFIX = "/hostfs";
          };
        };
        kostal2influx = {
          image = "quay.io/msf/kostal2influx:v0.2";
          user = "nobody:nogroup";
          extraOptions = ["--network=host"];
          environment = {
            INFLUXTOKEN = "6fm31K9UVWC2o0oADBWg_broHVpdV9egDoj51mMGy-pYvRNAPBB475qjWRTb-8N66mTOsXbeQcM8YVvzwxrLNw==";
            INFLUXHOST = "hopper-tail";
            KOSTALHOST = "192.168.0.11";
          };
        };
      };
    };
  };
}

