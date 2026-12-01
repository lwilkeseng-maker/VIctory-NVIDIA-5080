# A small launcher for the combined build: one window with three pages, PLAY (the button and a line that
# says what is chosen), SETTINGS (frame generation, DLSS, shader preload) and CONTROLS (key bindings). It starts
# scripts\play-foxhound.ps1 with the choices and closes.
# The game folder comes from victory.toml (game_dir) or VICTORY_GAME_DIR; the choices are kept in
# %LOCALAPPDATA%\victory\launcher.json (saved when they change and when PLAY is pressed).
#   powershell -NoProfile -ExecutionPolicy Bypass -STA -WindowStyle Hidden -File launcher\Victory-Play.ps1
# To check how it looks without showing it: VICTORY_LAUNCHER_SNAPSHOT=<png> renders the window to a
# picture, VICTORY_LAUNCHER_PAGE=settings or controls picks the page for that picture (default play).
# The CONTROLS page edits the mouse and keyboard bindings, %LOCALAPPDATA%\victory\bindings.ini (VICTORY_HOME
# if set; VICTORY_LAUNCHER_BINDINGS names another file, for tests), written only by its SAVE.
# This file must stay ASCII (Windows PowerShell 5.1 reads it as ANSI): use XAML entities for other glyphs.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase

$repo = Split-Path $PSScriptRoot -Parent
$play = Join-Path $repo 'scripts\play-foxhound.ps1'
$home_ = if ($env:VICTORY_HOME) { $env:VICTORY_HOME } else { Join-Path $env:LOCALAPPDATA 'victory' }
$saved = Join-Path $home_ 'launcher.json'

function Get-GameExe {
    $dir = $env:VICTORY_GAME_DIR
    $toml = Join-Path $repo 'victory.toml'
    if (-not $dir -and (Test-Path $toml)) {
        foreach ($line in Get-Content $toml) {
            if ($line -match "^\s*game_dir\s*=\s*['""](.+)['""]\s*$") { $dir = $Matches[1] }
        }
    }
    if ($dir) { Join-Path $dir 'game_scarlett_master.exe' }
}

$choice = [ordered]@{ FrameGen = 'Off'; Dlss = 'Quality'; Preload = $false }
if (Test-Path $saved) {
    try {
        $j = Get-Content $saved -Raw | ConvertFrom-Json
        foreach ($k in @($choice.Keys)) { if ($null -ne $j.$k) { $choice[$k] = $j.$k } }
    } catch { }
}

[xml]$xaml = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="Victory" Width="1100" Height="620" WindowStyle="None" AllowsTransparency="True"
        Background="Transparent" ResizeMode="NoResize" WindowStartupLocation="CenterScreen"
        FontFamily="Segoe UI" UseLayoutRounding="True">
  <Window.Resources>
    <!-- The neon: warm yellow at the top left, pink through the middle, magenta at the bottom. -->
    <LinearGradientBrush x:Key="Neon" StartPoint="0.15,0" EndPoint="0.85,1">
      <GradientStop Color="#FFD27A" Offset="0"/>
      <GradientStop Color="#FF7AC8" Offset="0.5"/>
      <GradientStop Color="#E030F0" Offset="1"/>
    </LinearGradientBrush>
    <LinearGradientBrush x:Key="NeonH" StartPoint="0,0" EndPoint="1,0">
      <GradientStop Color="#FFD27A" Offset="0"/>
      <GradientStop Color="#FF7AC8" Offset="0.5"/>
      <GradientStop Color="#E030F0" Offset="1"/>
    </LinearGradientBrush>

    <!-- Top navigation: dim text; the chosen one white with a short glowing neon underline. -->
    <Style x:Key="Tab" TargetType="RadioButton">
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Margin" Value="0,0,26,0"/>
      <Setter Property="GroupName" Value="Tabs"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="RadioButton">
            <StackPanel Background="Transparent">
              <TextBlock x:Name="T" Text="{TemplateBinding Content}" FontSize="12" FontWeight="Bold"
                         Foreground="#8C86A6" HorizontalAlignment="Center"/>
              <Grid HorizontalAlignment="Center" Margin="0,7,0,0" Width="24" Height="3">
                <Border x:Name="Glow" CornerRadius="1.5" Background="{StaticResource NeonH}" Opacity="0">
                  <Border.Effect><BlurEffect Radius="7"/></Border.Effect>
                </Border>
                <Border x:Name="Line" CornerRadius="1.5" Background="{StaticResource NeonH}" Opacity="0"/>
              </Grid>
            </StackPanel>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="T" Property="Foreground" Value="#B5AFCC"/>
              </Trigger>
              <Trigger Property="IsChecked" Value="True">
                <Setter TargetName="T" Property="Foreground" Value="White"/>
                <Setter TargetName="Glow" Property="Opacity" Value="1"/>
                <Setter TargetName="Line" Property="Opacity" Value="1"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <!-- Segmented choices on the settings page. -->
    <Style x:Key="Seg" TargetType="RadioButton">
      <Setter Property="Margin" Value="4,0"/>
      <Setter Property="Height" Value="40"/>
      <Setter Property="FontSize" Value="13"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="RadioButton">
            <Grid>
              <Border x:Name="Glow" CornerRadius="10" BorderThickness="2" BorderBrush="{StaticResource NeonH}" Opacity="0">
                <Border.Effect><BlurEffect Radius="10"/></Border.Effect>
              </Border>
              <Border x:Name="B" CornerRadius="10" BorderThickness="1" BorderBrush="#3B3552" Background="#2B2640">
                <TextBlock x:Name="T" Text="{TemplateBinding Content}" Foreground="#A39DBC" FontWeight="SemiBold"
                           HorizontalAlignment="Center" VerticalAlignment="Center"/>
              </Border>
            </Grid>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="B" Property="BorderBrush" Value="#5B5378"/>
                <Setter TargetName="T" Property="Foreground" Value="#E4E0F5"/>
              </Trigger>
              <Trigger Property="IsChecked" Value="True">
                <Setter TargetName="B" Property="BorderBrush" Value="{StaticResource NeonH}"/>
                <Setter TargetName="B" Property="BorderThickness" Value="1.5"/>
                <Setter TargetName="B" Property="Background" Value="#31283F"/>
                <Setter TargetName="T" Property="Foreground" Value="White"/>
                <Setter TargetName="Glow" Property="Opacity" Value="0.75"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <Style x:Key="Check" TargetType="CheckBox">
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Foreground" Value="#E4E0F5"/>
      <Setter Property="FontSize" Value="14"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="CheckBox">
            <StackPanel Orientation="Horizontal" Background="Transparent">
              <Grid Width="22" Height="22" VerticalAlignment="Center">
                <Border x:Name="Glow" CornerRadius="6" BorderThickness="2" BorderBrush="{StaticResource Neon}" Opacity="0">
                  <Border.Effect><BlurEffect Radius="8"/></Border.Effect>
                </Border>
                <Border x:Name="Box" CornerRadius="6" BorderThickness="1" BorderBrush="#5B5378" Background="#2B2640"/>
                <Path x:Name="Tick" Data="M 6,11.5 L 9.5,15 L 16.5,7.5" Stroke="White" StrokeThickness="2"
                      StrokeStartLineCap="Round" StrokeEndLineCap="Round" StrokeLineJoin="Round" Visibility="Collapsed"/>
              </Grid>
              <ContentPresenter Margin="12,0,0,0" VerticalAlignment="Center"/>
            </StackPanel>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="Box" Property="BorderBrush" Value="#7A7299"/>
              </Trigger>
              <Trigger Property="IsChecked" Value="True">
                <Setter TargetName="Box" Property="BorderBrush" Value="{StaticResource Neon}"/>
                <Setter TargetName="Box" Property="BorderThickness" Value="1.5"/>
                <Setter TargetName="Box" Property="Background" Value="#31283F"/>
                <Setter TargetName="Tick" Property="Visibility" Value="Visible"/>
                <Setter TargetName="Glow" Property="Opacity" Value="0.75"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <!-- A bound key on the controls page: neon outlined; glowing while it waits for a key. -->
    <Style x:Key="Chip" TargetType="Button">
      <Setter Property="Height" Value="26"/>
      <Setter Property="MinWidth" Value="40"/>
      <Setter Property="Margin" Value="6,0,0,0"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Focusable" Value="False"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Grid>
              <Border x:Name="Glow" CornerRadius="7" BorderThickness="2" BorderBrush="{StaticResource NeonH}" Opacity="0">
                <Border.Effect><BlurEffect Radius="8"/></Border.Effect>
              </Border>
              <Border x:Name="B" CornerRadius="7" BorderThickness="1" BorderBrush="{StaticResource NeonH}" Background="#2B2640" Padding="10,0">
                <TextBlock x:Name="T" Text="{TemplateBinding Content}" Foreground="White" FontSize="12" FontWeight="SemiBold"
                           HorizontalAlignment="Center" VerticalAlignment="Center"/>
              </Border>
            </Grid>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="Glow" Property="Opacity" Value="0.55"/>
                <Setter TargetName="B" Property="Background" Value="#31283F"/>
              </Trigger>
              <Trigger Property="Tag" Value="add">
                <Setter TargetName="B" Property="BorderBrush" Value="#463F5E"/>
                <Setter TargetName="T" Property="Foreground" Value="#8C86A6"/>
                <Setter TargetName="Glow" Property="Opacity" Value="0"/>
              </Trigger>
              <MultiTrigger>
                <MultiTrigger.Conditions>
                  <Condition Property="Tag" Value="add"/>
                  <Condition Property="IsMouseOver" Value="True"/>
                </MultiTrigger.Conditions>
                <Setter TargetName="B" Property="BorderBrush" Value="#7A7299"/>
                <Setter TargetName="T" Property="Foreground" Value="White"/>
              </MultiTrigger>
              <Trigger Property="Tag" Value="dup">
                <Setter TargetName="B" Property="BorderBrush" Value="#FF5C8A"/>
                <Setter TargetName="B" Property="BorderThickness" Value="1.5"/>
                <Setter TargetName="B" Property="Background" Value="#3A2236"/>
                <Setter TargetName="T" Property="Foreground" Value="#FF9DB8"/>
              </Trigger>
              <Trigger Property="Tag" Value="bad">
                <Setter TargetName="B" Property="BorderBrush" Value="#FF5C8A"/>
                <Setter TargetName="B" Property="Background" Value="#3A2236"/>
                <Setter TargetName="T" Property="Foreground" Value="#FFA3BC"/>
              </Trigger>
              <Trigger Property="Tag" Value="capture">
                <Setter TargetName="Glow" Property="Opacity" Value="1"/>
                <Setter TargetName="B" Property="BorderThickness" Value="1.5"/>
                <Setter TargetName="B" Property="Background" Value="#3A2A52"/>
                <Setter TargetName="T" Property="Foreground" Value="#FFE3F6"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <!-- Small buttons: a quiet outlined one and a neon one. -->
    <Style x:Key="Ghost" TargetType="Button">
      <Setter Property="Height" Value="34"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Focusable" Value="False"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="B" CornerRadius="10" BorderThickness="1" BorderBrush="#463F5E" Background="Transparent" Padding="14,0">
              <TextBlock x:Name="T" Text="{TemplateBinding Content}" Foreground="#B5AFCC" FontSize="11" FontWeight="Bold"
                         HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="B" Property="BorderBrush" Value="#7A7299"/>
                <Setter TargetName="B" Property="Background" Value="#14FFFFFF"/>
                <Setter TargetName="T" Property="Foreground" Value="White"/>
              </Trigger>
              <Trigger Property="IsEnabled" Value="False">
                <Setter TargetName="B" Property="Opacity" Value="0.35"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>
    <Style x:Key="NeonButton" TargetType="Button">
      <Setter Property="Height" Value="34"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Focusable" Value="False"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Grid x:Name="R">
              <Border x:Name="Glow" CornerRadius="10" BorderThickness="3" BorderBrush="{StaticResource NeonH}" Opacity="0.6">
                <Border.Effect><BlurEffect Radius="9"/></Border.Effect>
              </Border>
              <Border x:Name="B" CornerRadius="10" BorderThickness="1.5" BorderBrush="{StaticResource NeonH}" Background="#1F1A2C" Padding="18,0">
                <TextBlock Text="{TemplateBinding Content}" Foreground="White" FontSize="11" FontWeight="Bold"
                           HorizontalAlignment="Center" VerticalAlignment="Center"/>
              </Border>
            </Grid>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="Glow" Property="Opacity" Value="1"/>
                <Setter TargetName="B" Property="Background" Value="#291F38"/>
              </Trigger>
              <Trigger Property="IsPressed" Value="True">
                <Setter TargetName="B" Property="Background" Value="#35264A"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <!-- Mouse sensitivity: a thin track, filled with the neon up to a glowing white knob. -->
    <Style x:Key="NeonSlider" TargetType="Slider">
      <Setter Property="Focusable" Value="False"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Slider">
            <Grid Height="24" Background="Transparent">
              <Border Height="4" CornerRadius="2" Background="#3B3552" VerticalAlignment="Center"/>
              <Track x:Name="PART_Track">
                <Track.DecreaseRepeatButton>
                  <RepeatButton Command="{x:Static Slider.DecreaseLarge}" Focusable="False">
                    <RepeatButton.Template>
                      <ControlTemplate TargetType="RepeatButton">
                        <Grid Background="Transparent">
                          <Border Height="4" CornerRadius="2" Background="{StaticResource NeonH}" VerticalAlignment="Center">
                            <Border.Effect><DropShadowEffect Color="#F050D8" BlurRadius="8" ShadowDepth="0" Opacity="0.6"/></Border.Effect>
                          </Border>
                        </Grid>
                      </ControlTemplate>
                    </RepeatButton.Template>
                  </RepeatButton>
                </Track.DecreaseRepeatButton>
                <Track.IncreaseRepeatButton>
                  <RepeatButton Command="{x:Static Slider.IncreaseLarge}" Focusable="False">
                    <RepeatButton.Template>
                      <ControlTemplate TargetType="RepeatButton"><Border Background="Transparent"/></ControlTemplate>
                    </RepeatButton.Template>
                  </RepeatButton>
                </Track.IncreaseRepeatButton>
                <Track.Thumb>
                  <Thumb Focusable="False">
                    <Thumb.Template>
                      <ControlTemplate TargetType="Thumb">
                        <Ellipse Width="14" Height="14" Fill="White">
                          <Ellipse.Effect><DropShadowEffect Color="#F050D8" BlurRadius="12" ShadowDepth="0" Opacity="0.9"/></Ellipse.Effect>
                        </Ellipse>
                      </ControlTemplate>
                    </Thumb.Template>
                  </Thumb>
                </Track.Thumb>
              </Track>
            </Grid>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <!-- The hero's tiles: dark glass, a neon edge on hover. -->
    <Style x:Key="Tile" TargetType="Button">
      <Setter Property="Margin" Value="7,0"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Focusable" Value="False"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Grid>
              <Border x:Name="Glow" CornerRadius="12" BorderThickness="3" BorderBrush="{StaticResource NeonH}" Opacity="0">
                <Border.Effect><BlurEffect Radius="12"/></Border.Effect>
              </Border>
              <Border x:Name="B" CornerRadius="12" Background="#B81E1930" BorderBrush="#3A334F" BorderThickness="1" Padding="18,0">
                <ContentPresenter VerticalAlignment="Center"/>
              </Border>
            </Grid>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="Glow" Property="Opacity" Value="0.7"/>
                <Setter TargetName="B" Property="BorderBrush" Value="{StaticResource NeonH}"/>
                <Setter TargetName="B" Property="Background" Value="#D8271F3A"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>
    <Style x:Key="TileIcon" TargetType="TextBlock">
      <Setter Property="FontFamily" Value="Segoe Fluent Icons, Segoe MDL2 Assets"/>
      <Setter Property="FontSize" Value="24"/>
      <Setter Property="VerticalAlignment" Value="Center"/>
      <Setter Property="Foreground" Value="{StaticResource Neon}"/>
      <Setter Property="Effect">
        <Setter.Value><DropShadowEffect Color="#F050D8" BlurRadius="12" ShadowDepth="0" Opacity="0.7"/></Setter.Value>
      </Setter>
    </Style>
    <!-- Minimise and close. -->
    <Style x:Key="WinButton" TargetType="Button">
      <Setter Property="Width" Value="36"/>
      <Setter Property="Height" Value="30"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Focusable" Value="False"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="B" CornerRadius="8" Background="Transparent">
              <TextBlock x:Name="T" Text="{TemplateBinding Content}" FontFamily="Segoe Fluent Icons, Segoe MDL2 Assets" FontSize="10"
                         Foreground="#9A94B4" HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="B" Property="Background" Value="#22FFFFFF"/>
                <Setter TargetName="T" Property="Foreground" Value="White"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <Style x:Key="Section" TargetType="TextBlock">
      <Setter Property="Foreground" Value="#8A84A4"/>
      <Setter Property="FontSize" Value="11"/>
      <Setter Property="FontWeight" Value="Bold"/>
      <Setter Property="Margin" Value="0,0,0,9"/>
    </Style>
    <Style x:Key="Hint" TargetType="TextBlock">
      <Setter Property="Foreground" Value="#6E6888"/>
      <Setter Property="FontSize" Value="12"/>
    </Style>
  </Window.Resources>

  <Border x:Name="Root" CornerRadius="14" BorderThickness="1" BorderBrush="#3A334F" Background="#1C1828">
    <Grid>
      <Grid.Clip><RectangleGeometry Rect="0,0,1098,618" RadiusX="13" RadiusY="13"/></Grid.Clip>
      <Grid.ColumnDefinitions>
        <ColumnDefinition Width="210"/>
        <ColumnDefinition Width="*"/>
      </Grid.ColumnDefinitions>

      <!-- Sidebar: our mark, the library (one game) and where it lives. -->
      <Border Grid.Column="0" Background="#1C1828" BorderBrush="#2C2640" BorderThickness="0,0,1,0">
        <Grid Margin="20,22,16,20">
          <Grid.RowDefinitions>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="*"/>
            <RowDefinition Height="Auto"/>
          </Grid.RowDefinitions>
          <StackPanel Orientation="Horizontal">
            <Grid Width="34" Height="34">
              <Border CornerRadius="10" BorderThickness="4" BorderBrush="{StaticResource Neon}" Opacity="0.8">
                <Border.Effect><BlurEffect Radius="8"/></Border.Effect>
              </Border>
              <Border CornerRadius="10" BorderThickness="1.5" BorderBrush="{StaticResource Neon}" Background="#1D1929"/>
              <TextBlock Text="V" FontFamily="Segoe UI" FontWeight="Black" FontStyle="Italic" FontSize="19" Foreground="White"
                         HorizontalAlignment="Center" VerticalAlignment="Center" Margin="-2,-2,0,0"/>
            </Grid>
            <StackPanel Margin="12,0,0,0" VerticalAlignment="Center">
              <TextBlock Text="V I C T O R Y" Foreground="White" FontSize="13" FontWeight="Bold"/>
              <TextBlock Text="L A U N C H E R" Foreground="#6E6888" FontSize="9" FontWeight="Bold" Margin="0,2,0,0"/>
            </StackPanel>
          </StackPanel>
          <StackPanel Grid.Row="1" Margin="0,40,0,0">
            <TextBlock Text="M Y   L I B R A R Y" Style="{StaticResource Section}" Margin="4,0,0,10"/>
            <Grid>
              <Border CornerRadius="10" Background="#2B2440" BorderBrush="#3A3252" BorderThickness="1"/>
              <Border Width="3" HorizontalAlignment="Left" Margin="0,10,0,10" CornerRadius="1.5" Background="{StaticResource Neon}">
                <Border.Effect><DropShadowEffect Color="#F050D8" BlurRadius="10" ShadowDepth="0" Opacity="0.9"/></Border.Effect>
              </Border>
              <StackPanel Orientation="Horizontal" Margin="14,10,10,10">
                <Border Width="32" Height="32" CornerRadius="8" BorderThickness="1.2" BorderBrush="{StaticResource Neon}" Background="#1D1929">
                  <TextBlock Text="V" FontFamily="Segoe UI" FontWeight="Black" FontStyle="Italic" FontSize="16" Foreground="White"
                             HorizontalAlignment="Center" VerticalAlignment="Center" Margin="-2,-2,0,0"/>
                </Border>
                <StackPanel Margin="11,0,0,0" VerticalAlignment="Center">
                  <TextBlock Text="Victory" Foreground="White" FontSize="13" FontWeight="SemiBold"/>
                  <TextBlock x:Name="LibStatus" Text="Ready to play" Foreground="#9A94B4" FontSize="11" Margin="0,1,0,0"/>
                </StackPanel>
              </StackPanel>
            </Grid>
          </StackPanel>
          <StackPanel Grid.Row="3">
            <TextBlock Text="G A M E   F O L D E R" Style="{StaticResource Section}" Margin="4,0,0,6"/>
            <TextBlock x:Name="GameDir" Foreground="#8C86A6" FontSize="11" Margin="4,0,0,0" TextTrimming="CharacterEllipsis"/>
          </StackPanel>
        </Grid>
      </Border>

      <!-- Main area: top navigation over the hero (PLAY) or a page. -->
      <Grid Grid.Column="1">
        <Grid.Background>
          <RadialGradientBrush Center="0.5,0.35" GradientOrigin="0.5,0.35" RadiusX="0.7" RadiusY="0.8">
            <GradientStop Color="#2A2440" Offset="0"/>
            <GradientStop Color="#232032" Offset="1"/>
          </RadialGradientBrush>
        </Grid.Background>
        <Grid.RowDefinitions>
          <RowDefinition Height="60"/>
          <RowDefinition Height="*"/>
        </Grid.RowDefinitions>

        <!-- PLAY: the hero. Our own art, drawn here: a neon sunset over a skyline, palms and a grid. -->
        <Grid x:Name="PlayPage" Grid.RowSpan="2">
          <Viewbox x:Name="HeroArt" Stretch="UniformToFill">
            <!-- Our own art: a dark slate field with soft colour bleeding in from the corners and edges
                 (orange and amber top left, rose bottom left, magenta down the right). The zoom-blur burst
                 right of the middle is drawn in code (Add-HeroBurst), under these. -->
            <Canvas Width="888" Height="618" ClipToBounds="True" Background="#23232E">
              <Ellipse Canvas.Left="-300" Canvas.Top="-290" Width="860" Height="700">
                <Ellipse.Fill>
                  <RadialGradientBrush>
                    <GradientStop Color="#FFF0522A" Offset="0"/>
                    <GradientStop Color="#A8F68C3A" Offset="0.45"/>
                    <GradientStop Color="#00F7A23A" Offset="1"/>
                  </RadialGradientBrush>
                </Ellipse.Fill>
              </Ellipse>
              <Ellipse Canvas.Left="-290" Canvas.Top="290" Width="820" Height="660">
                <Ellipse.Fill>
                  <RadialGradientBrush>
                    <GradientStop Color="#FFF0306A" Offset="0"/>
                    <GradientStop Color="#A0FF5C8A" Offset="0.45"/>
                    <GradientStop Color="#00FF5C8A" Offset="1"/>
                  </RadialGradientBrush>
                </Ellipse.Fill>
              </Ellipse>
              <Ellipse Canvas.Left="560" Canvas.Top="-320" Width="680" Height="600">
                <Ellipse.Fill>
                  <RadialGradientBrush>
                    <GradientStop Color="#E0E040E8" Offset="0"/>
                    <GradientStop Color="#70C42BC8" Offset="0.45"/>
                    <GradientStop Color="#00C42BC8" Offset="1"/>
                  </RadialGradientBrush>
                </Ellipse.Fill>
              </Ellipse>
              <Ellipse Canvas.Left="640" Canvas.Top="60" Width="520" Height="560">
                <Ellipse.Fill>
                  <RadialGradientBrush>
                    <GradientStop Color="#C8C42BC8" Offset="0"/>
                    <GradientStop Color="#58E040E8" Offset="0.45"/>
                    <GradientStop Color="#00E040E8" Offset="1"/>
                  </RadialGradientBrush>
                </Ellipse.Fill>
              </Ellipse>
              <Ellipse Canvas.Left="540" Canvas.Top="380" Width="700" Height="520">
                <Ellipse.Fill>
                  <RadialGradientBrush>
                    <GradientStop Color="#E6B030D0" Offset="0"/>
                    <GradientStop Color="#70C42BC8" Offset="0.45"/>
                    <GradientStop Color="#00C42BC8" Offset="1"/>
                  </RadialGradientBrush>
                </Ellipse.Fill>
              </Ellipse>
              <Ellipse Canvas.Left="-120" Canvas.Top="120" Width="360" Height="380">
                <Ellipse.Fill>
                  <RadialGradientBrush>
                    <GradientStop Color="#50F7A23A" Offset="0"/>
                    <GradientStop Color="#20F0306A" Offset="0.45"/>
                    <GradientStop Color="#00F0306A" Offset="1"/>
                  </RadialGradientBrush>
                </Ellipse.Fill>
              </Ellipse>
            </Canvas>
          </Viewbox>
          <!-- A picture of the user's own (launcher-hero.png or .jpg next to launcher.json) replaces the art. -->
          <Image x:Name="HeroImage" Stretch="UniformToFill" Visibility="Collapsed"/>
          <!-- Shade: the left for the title, the top for the navigation, the bottom for the tiles. -->
          <Rectangle IsHitTestVisible="False">
            <Rectangle.Fill>
              <LinearGradientBrush StartPoint="0,0" EndPoint="1,0">
                <GradientStop Color="#301D1D27" Offset="0"/>
                <GradientStop Color="#381D1D27" Offset="0.3"/>
                <GradientStop Color="#181D1D27" Offset="0.55"/>
                <GradientStop Color="#001D1D27" Offset="0.7"/>
              </LinearGradientBrush>
            </Rectangle.Fill>
          </Rectangle>
          <Rectangle IsHitTestVisible="False">
            <Rectangle.Fill>
              <LinearGradientBrush StartPoint="0,0" EndPoint="0,1">
                <GradientStop Color="#601D1D27" Offset="0"/>
                <GradientStop Color="#001D1D27" Offset="0.14"/>
                <GradientStop Color="#001D1D27" Offset="0.66"/>
                <GradientStop Color="#701D1D27" Offset="1"/>
              </LinearGradientBrush>
            </Rectangle.Fill>
          </Rectangle>

          <StackPanel Margin="56,128,0,0" VerticalAlignment="Top" HorizontalAlignment="Left">
            <TextBlock Text="N A T I V E   R A Y   T R A C I N G   &#183;   R T X   5 0 8 0" Foreground="#FFE2A8" FontSize="11"
                       FontWeight="Bold" Margin="4,0,0,4"/>
            <TextBlock Text="V&#x2009;I&#x2009;C&#x2009;T&#x2009;O&#x2009;R&#x2009;Y" Foreground="White" FontSize="78" FontWeight="Black">
              <TextBlock.Effect><DropShadowEffect Color="#F050D8" BlurRadius="36" ShadowDepth="0" Opacity="0.45"/></TextBlock.Effect>
            </TextBlock>
            <Border Width="84" Height="3" CornerRadius="1.5" HorizontalAlignment="Left" Margin="6,2,0,0" Background="{StaticResource NeonH}">
              <Border.Effect><DropShadowEffect Color="#F050D8" BlurRadius="12" ShadowDepth="0" Opacity="0.9"/></Border.Effect>
            </Border>
            <TextBlock x:Name="Summary" Foreground="#D6D0E8" FontSize="13" Margin="6,18,0,26"/>
            <StackPanel Orientation="Horizontal" Margin="4,0,0,0">
              <Button x:Name="Play" Width="250" Height="58" Cursor="Hand" Content="P&#x2009;L&#x2009;A&#x2009;Y">
                <Button.Template>
                  <ControlTemplate TargetType="Button">
                    <Grid x:Name="R">
                      <Border x:Name="Bloom" Margin="-4" CornerRadius="18" BorderThickness="7" BorderBrush="{StaticResource NeonH}" Opacity="0.45">
                        <Border.Effect><BlurEffect Radius="24"/></Border.Effect>
                      </Border>
                      <Border x:Name="Glow" CornerRadius="15" BorderThickness="3" BorderBrush="{StaticResource NeonH}" Opacity="0.8">
                        <Border.Effect><BlurEffect Radius="9"/></Border.Effect>
                      </Border>
                      <Border x:Name="B" CornerRadius="15" BorderThickness="2" BorderBrush="{StaticResource NeonH}" Background="#E01F1A2C">
                        <TextBlock Text="{TemplateBinding Content}" Foreground="White" FontSize="19" FontWeight="Bold"
                                   HorizontalAlignment="Center" VerticalAlignment="Center">
                          <TextBlock.Effect><DropShadowEffect Color="#F050D8" BlurRadius="14" ShadowDepth="0" Opacity="0.6"/></TextBlock.Effect>
                        </TextBlock>
                      </Border>
                    </Grid>
                    <ControlTemplate.Triggers>
                      <Trigger Property="IsMouseOver" Value="True">
                        <Setter TargetName="Bloom" Property="Opacity" Value="0.85"/>
                        <Setter TargetName="Glow" Property="Opacity" Value="1"/>
                        <Setter TargetName="B" Property="Background" Value="#F0291F38"/>
                      </Trigger>
                      <Trigger Property="IsPressed" Value="True">
                        <Setter TargetName="B" Property="Background" Value="#35264A"/>
                      </Trigger>
                      <Trigger Property="IsEnabled" Value="False">
                        <Setter TargetName="R" Property="Opacity" Value="0.35"/>
                      </Trigger>
                    </ControlTemplate.Triggers>
                  </ControlTemplate>
                </Button.Template>
              </Button>
              <StackPanel Margin="22,0,0,0" VerticalAlignment="Center">
                <TextBlock Text="Release build" Foreground="White" FontSize="12" FontWeight="SemiBold"/>
                <TextBlock Text="2560 &#215; 1440" Foreground="#9A94B4" FontSize="12" Margin="0,2,0,0"/>
              </StackPanel>
            </StackPanel>
          </StackPanel>

          <UniformGrid x:Name="Tiles" Columns="3" VerticalAlignment="Bottom" Height="84" Margin="50,0,42,34">
            <Button x:Name="TileSettings" Style="{StaticResource Tile}">
              <StackPanel Orientation="Horizontal">
                <TextBlock Text="&#xE713;" Style="{StaticResource TileIcon}"/>
                <StackPanel VerticalAlignment="Center" Margin="14,0,0,0">
                  <TextBlock Text="Settings" Foreground="White" FontSize="14" FontWeight="SemiBold"/>
                  <TextBlock x:Name="TileSettingsSub" Foreground="#9A94B4" FontSize="12" Margin="0,3,0,0"/>
                </StackPanel>
              </StackPanel>
            </Button>
            <Button x:Name="TileControls" Style="{StaticResource Tile}">
              <StackPanel Orientation="Horizontal">
                <TextBlock Text="&#xE765;" Style="{StaticResource TileIcon}"/>
                <StackPanel VerticalAlignment="Center" Margin="14,0,0,0">
                  <TextBlock Text="Controls" Foreground="White" FontSize="14" FontWeight="SemiBold"/>
                  <TextBlock Text="Mouse and keyboard keys" Foreground="#9A94B4" FontSize="12" Margin="0,3,0,0"/>
                </StackPanel>
              </StackPanel>
            </Button>
            <Border x:Name="LastTile" Margin="7,0" CornerRadius="12" Background="#B81E1930" BorderBrush="#3A334F" BorderThickness="1" Padding="18,0">
              <StackPanel Orientation="Horizontal">
                <TextBlock Text="&#xEC4A;" Style="{StaticResource TileIcon}"/>
                <StackPanel VerticalAlignment="Center" Margin="14,0,0,0">
                  <TextBlock Text="Last session" Foreground="White" FontSize="14" FontWeight="SemiBold"/>
                  <TextBlock x:Name="LastSub" Foreground="#9A94B4" FontSize="12" Margin="0,3,0,0"/>
                </StackPanel>
              </StackPanel>
            </Border>
          </UniformGrid>
        </Grid>

        <!-- Top navigation: store-style tabs on the right, then minimise and close. -->
        <Grid Grid.Row="0" Margin="0,0,14,0">
          <StackPanel Orientation="Horizontal" HorizontalAlignment="Right" VerticalAlignment="Center">
            <StackPanel Orientation="Horizontal" VerticalAlignment="Center" Margin="0,8,18,0">
              <RadioButton x:Name="TabPlay" Style="{StaticResource Tab}" Content="P&#x2009;L&#x2009;A&#x2009;Y" IsChecked="True"/>
              <RadioButton x:Name="TabSettings" Style="{StaticResource Tab}"
                           Content="S&#x2009;E&#x2009;T&#x2009;T&#x2009;I&#x2009;N&#x2009;G&#x2009;S"/>
              <RadioButton x:Name="TabControls" Style="{StaticResource Tab}"
                           Content="C&#x2009;O&#x2009;N&#x2009;T&#x2009;R&#x2009;O&#x2009;L&#x2009;S"/>
            </StackPanel>
            <Border Width="1" Height="18" Background="#3A334F" Margin="0,0,10,0"/>
            <Button x:Name="Minimize" Style="{StaticResource WinButton}" Content="&#xE921;"/>
            <Button x:Name="Close" Style="{StaticResource WinButton}" Content="&#xE8BB;"/>
          </StackPanel>
        </Grid>

        <!-- SETTINGS page -->
        <Grid x:Name="SettingsPage" Grid.Row="1" Width="640" HorizontalAlignment="Center" Margin="0,8,0,30" Visibility="Collapsed">
          <Grid.RowDefinitions>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="*"/>
            <RowDefinition Height="Auto"/>
          </Grid.RowDefinitions>
          <StackPanel Grid.Row="0" Margin="4,0,0,26">
            <TextBlock Text="Settings" Foreground="White" FontSize="28" FontWeight="SemiBold"/>
            <Border Width="40" Height="3" CornerRadius="1.5" HorizontalAlignment="Left" Margin="2,8,0,0" Background="{StaticResource NeonH}">
              <Border.Effect><DropShadowEffect Color="#F050D8" BlurRadius="10" ShadowDepth="0" Opacity="0.9"/></Border.Effect>
            </Border>
            <TextBlock Text="Used the next time you press PLAY, and kept for the time after." Foreground="#8C86A6" FontSize="13" Margin="0,10,0,0"/>
          </StackPanel>
          <StackPanel Grid.Row="1" Margin="0,0,0,24">
            <TextBlock Text="F R A M E   G E N E R A T I O N" Style="{StaticResource Section}" Margin="4,0,0,9"/>
            <UniformGrid x:Name="FrameGen" Columns="4">
              <RadioButton Style="{StaticResource Seg}" GroupName="FrameGen" Content="Off"/>
              <RadioButton Style="{StaticResource Seg}" GroupName="FrameGen" Content="2x"/>
              <RadioButton Style="{StaticResource Seg}" GroupName="FrameGen" Content="3x"/>
              <RadioButton Style="{StaticResource Seg}" GroupName="FrameGen" Content="4x"/>
            </UniformGrid>
          </StackPanel>
          <StackPanel Grid.Row="2" Margin="0,0,0,24">
            <TextBlock Text="D L S S" Style="{StaticResource Section}" Margin="4,0,0,9"/>
            <UniformGrid x:Name="Dlss" Columns="4">
              <RadioButton Style="{StaticResource Seg}" GroupName="Dlss" Content="Quality"/>
              <RadioButton Style="{StaticResource Seg}" GroupName="Dlss" Content="Balanced"/>
              <RadioButton Style="{StaticResource Seg}" GroupName="Dlss" Content="Performance"/>
              <RadioButton Style="{StaticResource Seg}" GroupName="Dlss" Content="DLAA"/>
            </UniformGrid>
          </StackPanel>
          <StackPanel Grid.Row="3" Margin="4,0,4,0">
            <TextBlock Text="S H A D E R S" Style="{StaticResource Section}"/>
            <CheckBox x:Name="Preload" Style="{StaticResource Check}" Content="Preload shaders first"/>
            <TextBlock Style="{StaticResource Hint}" Margin="34,4,0,0" Text="Only needed after an update; takes a while."/>
          </StackPanel>
          <TextBlock Grid.Row="5" Style="{StaticResource Hint}" FontSize="11" HorizontalAlignment="Center"
                     Text="Saved as you change them  &#183;  release build  &#183;  1440p"/>
        </Grid>
        <!-- CONTROLS page: the mouse and keyboard bindings (bindings.ini). The rows are made in code. -->
        <Grid x:Name="ControlsPage" Grid.Row="1" Width="680" HorizontalAlignment="Center" Margin="0,8,0,24" Visibility="Collapsed">
          <Grid.RowDefinitions>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="*"/>
            <RowDefinition Height="Auto"/>
          </Grid.RowDefinitions>
          <StackPanel Grid.Row="0" Margin="4,0,0,26">
            <TextBlock Text="Controls" Foreground="White" FontSize="28" FontWeight="SemiBold"/>
            <Border Width="40" Height="3" CornerRadius="1.5" HorizontalAlignment="Left" Margin="2,8,0,0" Background="{StaticResource NeonH}">
              <Border.Effect><DropShadowEffect Color="#F050D8" BlurRadius="10" ShadowDepth="0" Opacity="0.9"/></Border.Effect>
            </Border>
            <TextBlock Text="Mouse and keyboard, as the game reads them from bindings.ini when it starts." Foreground="#8C86A6" FontSize="13" Margin="0,10,0,0"/>
          </StackPanel>
          <Grid Grid.Row="1" Margin="4,0,14,8">
            <Grid.ColumnDefinitions>
              <ColumnDefinition Width="Auto"/>
              <ColumnDefinition Width="*"/>
              <ColumnDefinition Width="Auto"/>
            </Grid.ColumnDefinitions>
            <TextBlock Text="M O U S E   S E N S I T I V I T Y" Style="{StaticResource Section}" Margin="0" VerticalAlignment="Center"/>
            <Slider x:Name="Sens" Grid.Column="1" Style="{StaticResource NeonSlider}" Margin="18,0,14,0" VerticalAlignment="Center"
                    Minimum="0.015" Maximum="0.6" SmallChange="0.005" LargeChange="0.015" TickFrequency="0.005"
                    IsSnapToTickEnabled="True" IsMoveToPointEnabled="True"/>
            <TextBlock x:Name="SensValue" Grid.Column="2" Width="40" TextAlignment="Right" Foreground="White" FontSize="13"
                       FontWeight="SemiBold" VerticalAlignment="Center"/>
          </Grid>
          <Border Grid.Row="2" BorderThickness="0,1,0,1" BorderBrush="#2E2843" Margin="0,0,0,0">
            <ScrollViewer x:Name="BindScroll" VerticalScrollBarVisibility="Auto" HorizontalScrollBarVisibility="Disabled"
                          Focusable="False" Padding="0,2,0,8">
              <ScrollViewer.Resources>
                <Style TargetType="ScrollBar">
                  <Setter Property="Width" Value="6"/>
                  <Setter Property="MinWidth" Value="6"/>
                  <Setter Property="Margin" Value="0,8,0,8"/>
                  <Setter Property="Template">
                    <Setter.Value>
                      <ControlTemplate TargetType="ScrollBar">
                        <Track x:Name="PART_Track" IsDirectionReversed="True">
                          <Track.Thumb>
                            <Thumb>
                              <Thumb.Template>
                                <ControlTemplate TargetType="Thumb"><Border CornerRadius="3" Background="#4A4366"/></ControlTemplate>
                              </Thumb.Template>
                            </Thumb>
                          </Track.Thumb>
                        </Track>
                      </ControlTemplate>
                    </Setter.Value>
                  </Setter>
                </Style>
              </ScrollViewer.Resources>
              <StackPanel x:Name="BindList" Margin="4,0,14,0"/>
            </ScrollViewer>
          </Border>
          <Grid Grid.Row="3" Margin="4,12,14,0" MinHeight="34">
            <Grid.ColumnDefinitions>
              <ColumnDefinition Width="*"/>
              <ColumnDefinition Width="Auto"/>
            </Grid.ColumnDefinitions>
            <TextBlock x:Name="BindStatus" FontSize="12" Foreground="#6E6888" TextWrapping="Wrap" VerticalAlignment="Center"
                       Margin="0,0,14,0" MaxHeight="34" TextTrimming="CharacterEllipsis"/>
            <StackPanel x:Name="BindButtons" Grid.Column="1" Orientation="Horizontal" VerticalAlignment="Center">
              <Button x:Name="BindReset" Style="{StaticResource Ghost}" Content="RESET TO DEFAULTS" Margin="0,0,10,0"/>
              <Button x:Name="BindSave" Style="{StaticResource NeonButton}" Content="S&#x2009;A&#x2009;V&#x2009;E" MinWidth="88"/>
            </StackPanel>
            <Grid x:Name="ResetAsk" Grid.ColumnSpan="2" Visibility="Collapsed">
              <TextBlock Text="Put every key and the sensitivity back to the defaults?" Foreground="#FFA3BC" FontSize="12"
                         VerticalAlignment="Center" TextWrapping="Wrap" Margin="0,0,200,0"/>
              <StackPanel Orientation="Horizontal" HorizontalAlignment="Right" VerticalAlignment="Center">
                <Button x:Name="ResetNo" Style="{StaticResource Ghost}" Content="CANCEL" Margin="0,0,10,0"/>
                <Button x:Name="ResetYes" Style="{StaticResource NeonButton}" Content="R&#x2009;E&#x2009;S&#x2009;E&#x2009;T" MinWidth="88"/>
              </StackPanel>
            </Grid>
          </Grid>
        </Grid>
      </Grid>
    </Grid>
  </Border>
</Window>
'@

$window = [Windows.Markup.XamlReader]::Load((New-Object System.Xml.XmlNodeReader $xaml))
$ui = @{}
foreach ($n in 'Close', 'Play', 'FrameGen', 'Dlss', 'Preload', 'Summary', 'TabPlay', 'TabSettings', 'TabControls',
    'PlayPage', 'SettingsPage', 'ControlsPage', 'Sens', 'SensValue', 'BindScroll', 'BindList', 'BindStatus', 'BindButtons',
    'BindReset', 'BindSave', 'ResetAsk', 'ResetNo', 'ResetYes', 'Minimize', 'LibStatus', 'GameDir', 'Tiles', 'TileSettings',
    'TileSettingsSub', 'TileControls', 'LastTile', 'LastSub', 'HeroArt', 'HeroImage') {
    $ui[$n] = $window.FindName($n)
}

function Select-Item($group, $text) {
    foreach ($item in $group.Children) { if ($item.Content -eq $text) { $item.IsChecked = $true; return } }
    $group.Children[0].IsChecked = $true
}
function Get-Picked($group) {
    foreach ($item in $group.Children) { if ($item.IsChecked) { return [string]$item.Content } }
    [string]$group.Children[0].Content
}
Select-Item $ui.FrameGen $choice.FrameGen
Select-Item $ui.Dlss $choice.Dlss
$ui.Preload.IsChecked = [bool]$choice.Preload

$exe = Get-GameExe
$gameMissing = (-not $exe -or -not (Test-Path $exe))
if ($gameMissing) { $ui.Play.IsEnabled = $false }

function Read-Choice {
    $choice.FrameGen = Get-Picked $ui.FrameGen
    $choice.Dlss = Get-Picked $ui.Dlss
    $choice.Preload = [bool]$ui.Preload.IsChecked
}
function Save-Choice {
    New-Item -ItemType Directory -Force $home_ | Out-Null
    $choice | ConvertTo-Json | Set-Content $saved -Encoding UTF8
}
function Update-Summary {
    $dot = "  $([char]0xB7)  "
    $dlss = if ($choice.Dlss -eq 'DLAA') { 'DLAA' } else { "DLSS $($choice.Dlss)" }
    $fg = if ($choice.FrameGen -eq 'Off') { 'Frame gen off' } else { "Frame gen $($choice.FrameGen)" }
    $ui.TileSettingsSub.Text = "$dlss$dot$fg"
    if ($gameMissing) {
        $pink = [Windows.Media.BrushConverter]::new().ConvertFromString('#FF7A9A')
        $ui.Summary.Text = 'GAME NOT FOUND: set game_dir in victory.toml'
        $ui.Summary.Foreground = $pink
        $ui.LibStatus.Text = 'Game not found'
        $ui.LibStatus.Foreground = $pink
        return
    }
    $parts = @($dlss, $fg, 'Ray tracing on')
    if ($choice.Preload) { $parts += 'Preload shaders' }
    $ui.Summary.Text = $parts -join $dot
}

# The sidebar's game folder.
$gameDir = if ($exe) { Split-Path $exe -Parent } else { $null }
$ui.GameDir.Text = if ($gameDir) { $gameDir } else { 'not set (victory.toml game_dir)' }
$ui.GameDir.ToolTip = $ui.GameDir.Text

# The hero: a picture of the user's own next to launcher.json (launcher-hero.png or .jpg) over our drawn art.
foreach ($name in 'launcher-hero.png', 'launcher-hero.jpg', 'launcher-hero.jpeg') {
    $f = Join-Path $home_ $name
    if (-not (Test-Path -LiteralPath $f)) { continue }
    try {
        $img = New-Object Windows.Media.Imaging.BitmapImage
        $img.BeginInit()
        $img.CacheOption = [Windows.Media.Imaging.BitmapCacheOption]::OnLoad
        $img.UriSource = New-Object Uri $f
        $img.EndInit()
        $ui.HeroImage.Source = $img
        $ui.HeroImage.Visibility = 'Visible'
        $ui.HeroArt.Visibility = 'Collapsed'
    } catch { }
    break
}

# The hero's burst: thin streaks out from a point right of the middle, as a zoom blur would smear them.
# Each is a wedge, its colour (cream, beige, terracotta, teal, sea green, steel blue, white) brightest
# at the inner end and going to grey then nothing outwards; a soft glow at the centre, a blur over it all
# and a vignette round it. Seeded, so it looks the same every time. Drawn under the corner colour.
function Add-HeroBurst($canvas) {
    $rnd = New-Object Random 1977
    $cx = 615.0; $cy = 300.0
    $grey = [Windows.Media.Color]::FromRgb(0x5A, 0x5A, 0x66)
    $hues = @('#F2E4C8', '#D8C2A0', '#C8553D', '#D0664A', '#2FA59A', '#3FBF9F', '#4F7FB0', '#6A8FC0', '#FFFFFF', '#F2E4C8')
    $burst = New-Object Windows.Controls.Canvas
    $glow = New-Object Windows.Shapes.Ellipse
    $glow.Width = 300; $glow.Height = 300
    [Windows.Controls.Canvas]::SetLeft($glow, $cx - 150); [Windows.Controls.Canvas]::SetTop($glow, $cy - 150)
    $g = New-Object Windows.Media.RadialGradientBrush
    $g.GradientStops.Add((New-Object Windows.Media.GradientStop ([Windows.Media.Color]::FromArgb(0x90, 0xFA, 0xEE, 0xDA)), 0))
    $g.GradientStops.Add((New-Object Windows.Media.GradientStop ([Windows.Media.Color]::FromArgb(0x26, 0xB8, 0xB4, 0xC0)), 0.4))
    $g.GradientStops.Add((New-Object Windows.Media.GradientStop ([Windows.Media.Color]::FromArgb(0, 0x5A, 0x5A, 0x66)), 1))
    $glow.Fill = $g
    [void]$burst.Children.Add($glow)
    for ($i = 0; $i -lt 150; $i++) {
        $angle = $rnd.NextDouble() * 2 * [math]::PI
        $inner = 6 + $rnd.NextDouble() * 46
        $long = 140 + [math]::Pow($rnd.NextDouble(), 0.7) * 520
        $half = 0.6 + $rnd.NextDouble() * 4.2
        $dx = [math]::Cos($angle); $dy = [math]::Sin($angle)
        $x0 = $cx + $dx * $inner; $y0 = $cy + $dy * $inner
        $x1 = $cx + $dx * ($inner + $long); $y1 = $cy + $dy * ($inner + $long)
        $fig = New-Object Windows.Media.PathFigure
        $fig.StartPoint = [Windows.Point]::new($x0 - $dy * 0.3, $y0 + $dx * 0.3)
        $fig.IsClosed = $true
        $fig.Segments.Add((New-Object Windows.Media.LineSegment ([Windows.Point]::new($x1 - $dy * $half, $y1 + $dx * $half)), $false))
        $fig.Segments.Add((New-Object Windows.Media.LineSegment ([Windows.Point]::new($x1 + $dy * $half, $y1 - $dx * $half)), $false))
        $fig.Segments.Add((New-Object Windows.Media.LineSegment ([Windows.Point]::new($x0 + $dy * 0.3, $y0 - $dx * 0.3)), $false))
        $geo = New-Object Windows.Media.PathGeometry
        $geo.Figures.Add($fig)
        $c = [Windows.Media.ColorConverter]::ConvertFromString($hues[$rnd.Next($hues.Count)])
        $mid = [Windows.Media.Color]::FromRgb([byte](($c.R + $grey.R) / 2), [byte](($c.G + $grey.G) / 2), [byte](($c.B + $grey.B) / 2))
        $strength = 0.5 + $rnd.NextDouble() * 0.5
        $fill = New-Object Windows.Media.LinearGradientBrush
        $fill.MappingMode = 'Absolute'
        $fill.StartPoint = [Windows.Point]::new($x0, $y0); $fill.EndPoint = [Windows.Point]::new($x1, $y1)
        $fill.GradientStops.Add((New-Object Windows.Media.GradientStop ([Windows.Media.Color]::FromArgb([byte](255 * $strength), $c.R, $c.G, $c.B)), 0))
        $fill.GradientStops.Add((New-Object Windows.Media.GradientStop ([Windows.Media.Color]::FromArgb([byte](170 * $strength), $mid.R, $mid.G, $mid.B)), 0.38))
        $fill.GradientStops.Add((New-Object Windows.Media.GradientStop ([Windows.Media.Color]::FromArgb(0, $grey.R, $grey.G, $grey.B)), 1))
        $path = New-Object Windows.Shapes.Path
        $path.Data = $geo
        $path.Fill = $fill
        [void]$burst.Children.Add($path)
    }
    $blur = New-Object Windows.Media.Effects.BlurEffect
    $blur.Radius = 5
    $burst.Effect = $blur
    # The vignette: the slate closing in around the burst.
    $vig = New-Object Windows.Shapes.Rectangle
    $vig.Width = 888; $vig.Height = 618
    $v = New-Object Windows.Media.RadialGradientBrush
    $v.MappingMode = 'Absolute'
    $v.Center = [Windows.Point]::new($cx, $cy); $v.GradientOrigin = $v.Center
    $v.RadiusX = 560; $v.RadiusY = 470
    $v.GradientStops.Add((New-Object Windows.Media.GradientStop ([Windows.Media.Color]::FromArgb(0, 0x23, 0x23, 0x2E)), 0.35))
    $v.GradientStops.Add((New-Object Windows.Media.GradientStop ([Windows.Media.Color]::FromArgb(0xC8, 0x23, 0x23, 0x2E)), 1))
    $vig.Fill = $v
    $canvas.Children.Insert(0, $vig)
    $canvas.Children.Insert(0, $burst)
}
try { Add-HeroBurst $ui.HeroArt.Child } catch { }

# The last session tile: the fps lines (`INFO victory_gpu::host: 11.6 fps, ...`) near the end of the newest
# game log, averaged. Only the last MiB is read (the logs run to tens of MiB); no log, no tile.
function Get-LastSession {
    $logs = Join-Path $home_ 'logs'
    if (-not (Test-Path -LiteralPath $logs)) { return $null }
    $log = Get-ChildItem -LiteralPath $logs -Filter 'victory-nvidia-*.log' -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $log) { return $null }
    $fs = [IO.File]::Open($log.FullName, 'Open', 'Read', 'ReadWrite, Delete')
    try {
        $take = [math]::Min($fs.Length, 1MB)
        [void]$fs.Seek(-$take, 'End')
        $buf = New-Object byte[] $take
        $got = $fs.Read($buf, 0, $take)
        $text = [Text.Encoding]::UTF8.GetString($buf, 0, $got)
    } finally { $fs.Dispose() }
    $found = [regex]::Matches($text, 'victory_gpu::host: ([0-9]+(?:\.[0-9]+)?) fps,')
    if ($found.Count -eq 0) { return $null }
    $sum = 0.0
    foreach ($m in $found) { $sum += [double]::Parse($m.Groups[1].Value, [Globalization.CultureInfo]::InvariantCulture) }
    $when = $log.LastWriteTime
    if ($log.Name -match '(\d{8})-(\d{6})') {
        $when = [datetime]::ParseExact($Matches[1] + $Matches[2], 'yyyyMMddHHmmss', [Globalization.CultureInfo]::InvariantCulture)
    }
    $day = if ($when.Date -eq (Get-Date).Date) { 'Today' } elseif ($when.Date -eq (Get-Date).Date.AddDays(-1)) { 'Yesterday' } else { $when.ToString('d MMM', [Globalization.CultureInfo]::InvariantCulture) }
    @{ Fps = $sum / $found.Count; When = "$day $($when.ToString('HH:mm', [Globalization.CultureInfo]::InvariantCulture))"; Count = $found.Count; File = $log.Name }
}
$last = $null
try { $last = Get-LastSession } catch { }
if ($last) {
    $ui.LastSub.Text = ('{0:0.0} fps average  {1}  {2}' -f $last.Fps, [char]0xB7, $last.When)
    $ui.LastTile.ToolTip = "Average of the last $($last.Count) fps reports in $($last.File)"
} else {
    $ui.LastTile.Visibility = 'Collapsed'
    $ui.Tiles.Columns = 2
    $ui.Tiles.Margin = [Windows.Thickness]::new(50, 0, 300, 34)
}
# ---- CONTROLS: the mouse and keyboard bindings ------------------------------------------------------
# bindings.ini (crates\victory-hle\src\modules\mnk.rs reads it): one `Name = key, key` line per pad input,
# `Sensitivity = 0.135`, `#` starts a comment (whole line or the rest of one), names in any case, no sections.
# A line the game cannot read (an unknown name, an empty or unknown key) turns mouse and keyboard off, so
# only names its parser takes are written. An input with no key is written as the comment `# Name =` (the
# game skips it; this page reads it back as "not bound"). Lines this page does not change are kept as they
# are, comments included. Like F1's KEY BINDINGS (menu.rs), Esc cancels a wait for a key and F1 is not bound.
$bindPath = if ($env:VICTORY_LAUNCHER_BINDINGS) { $env:VICTORY_LAUNCHER_BINDINGS } else { Join-Path $home_ 'bindings.ini' }
$bindDefaults = Join-Path $repo 'bindings.txt'
$invariant = [Globalization.CultureInfo]::InvariantCulture

$actions = @(
    @('MOVEMENT', 'MoveUp', 'Move forward', ''), @('MOVEMENT', 'MoveDown', 'Move back', ''),
    @('MOVEMENT', 'MoveLeft', 'Move left', ''), @('MOVEMENT', 'MoveRight', 'Move right', ''),
    @('ACTIONS', 'RT', 'Shoot, accelerate', 'RT'), @('ACTIONS', 'LT', 'Aim, brake', 'LT'),
    @('ACTIONS', 'A', 'Confirm', 'A'), @('ACTIONS', 'B', 'Back', 'B'), @('ACTIONS', 'X', 'X button', ''),
    @('ACTIONS', 'Y', 'Car in or out', 'Y'), @('ACTIONS', 'LB', 'Left bumper', 'LB'), @('ACTIONS', 'RB', 'Right bumper', 'RB'),
    @('ACTIONS', 'LS', 'Left stick click', 'LS'), @('ACTIONS', 'RS', 'Right stick click', 'RS'),
    @('MENUS AND D-PAD', 'Menu', 'Menu', ''), @('MENUS AND D-PAD', 'View', 'View', ''),
    @('MENUS AND D-PAD', 'DpadUp', 'D-pad up', ''), @('MENUS AND D-PAD', 'DpadDown', 'D-pad down', ''),
    @('MENUS AND D-PAD', 'DpadLeft', 'D-pad left', ''), @('MENUS AND D-PAD', 'DpadRight', 'D-pad right', '')
) | ForEach-Object { [pscustomobject]@{ Group = $_[0]; Name = $_[1]; Label = $_[2]; Pad = $_[3] } }
$actionNames = @{}   # any case -> the name as written
foreach ($a in $actions) { $actionNames[$a.Name] = $a.Name }

# The names mnk.rs `key()` takes besides A-Z, 0-9 and 0x01-0xFE (hashtable keys ignore case, as it does).
$keyVk = @{ MOUSE1 = 1; MOUSE2 = 2; MOUSE3 = 4; MOUSE4 = 5; MOUSE5 = 6; WHEELUP = 0x0E; WHEELDOWN = 0x0F; BACKSPACE = 8; TAB = 9
    ENTER = 13; SHIFT = 16; CTRL = 17; ALT = 18; ESC = 27; SPACE = 32; LEFT = 37; UP = 38; RIGHT = 39; DOWN = 40 }
# How a key is written (menu.rs `name()`: these, else A-Z / 0-9, else 0xNN).
$vkToken = @{ 1 = 'Mouse1'; 2 = 'Mouse2'; 4 = 'Mouse3'; 5 = 'Mouse4'; 6 = 'Mouse5'; 0x0E = 'WheelUp'; 0x0F = 'WheelDown'
    8 = 'Backspace'; 9 = 'Tab'; 13 = 'Enter'; 16 = 'Shift'; 17 = 'Ctrl'; 18 = 'Alt'; 27 = 'Esc'; 32 = 'Space'
    37 = 'Left'; 38 = 'Up'; 39 = 'Right'; 40 = 'Down' }
# How a key is shown on its chip, where that differs from how it is written.
$vkLabel = @{ 1 = 'Left click'; 2 = 'Right click'; 4 = 'Middle click'; 5 = 'Mouse 4'; 6 = 'Mouse 5'; 0x0E = 'Wheel up'
    0x0F = 'Wheel down'; 37 = "$([char]0x2190) Left"; 38 = "$([char]0x2191) Up"; 39 = "$([char]0x2192) Right"
    40 = "$([char]0x2193) Down"; 0x13 = 'Pause'; 0x14 = 'Caps Lock'; 0x21 = 'Page Up'; 0x22 = 'Page Down'; 0x23 = 'End'
    0x24 = 'Home'; 0x2D = 'Insert'; 0x2E = 'Delete'; 0x5D = 'Menu key'; 0x6A = 'Num *'; 0x6B = 'Num +'; 0x6D = 'Num -'
    0x6E = 'Num .'; 0x6F = 'Num /'; 0x90 = 'Num Lock'; 0x91 = 'Scroll Lock'; 0xA0 = 'Left Shift'; 0xA1 = 'Right Shift'
    0xA2 = 'Left Ctrl'; 0xA3 = 'Right Ctrl'; 0xA4 = 'Left Alt'; 0xA5 = 'Right Alt'; 0xBA = ';'; 0xBB = '='; 0xBC = ','
    0xBD = '-'; 0xBE = '.'; 0xBF = '/'; 0xC0 = '`'; 0xDB = '['; 0xDC = '\'; 0xDD = ']'; 0xDE = "'"; 0xE2 = '\ (ISO)' }
for ($i = 0; $i -lt 10; $i++) { $vkLabel[0x60 + $i] = "Num $i" }
for ($i = 2; $i -le 24; $i++) { $vkLabel[0x6F + $i] = "F$i" }

# The virtual key a written key names, as mnk.rs reads it; $null if the game would not take it.
function Get-Vk([string]$token) {
    $n = $token.Trim().ToUpperInvariant()
    if ($n -cmatch '^[A-Z0-9]$') { return [int][char]$n }
    if ($n.StartsWith('0X')) {
        $v = 0
        if ([int]::TryParse($n.Substring(2), [Globalization.NumberStyles]::AllowHexSpecifier, $invariant, [ref]$v) -and $v -gt 0 -and $v -lt 255) { return $v }
        return $null
    }
    if ($n -and $keyVk.ContainsKey($n)) { return $keyVk[$n] }
    $null
}
function Get-KeyToken([int]$vk) {
    if (($vk -ge 0x41 -and $vk -le 0x5A) -or ($vk -ge 0x30 -and $vk -le 0x39)) { return [string][char]$vk }
    if ($vkToken.ContainsKey($vk)) { return $vkToken[$vk] }
    '0x{0:X2}' -f $vk
}
function Get-KeyLabel([string]$token) {
    $vk = Get-Vk $token
    if ($null -eq $vk) { if ($token.Trim()) { return $token.Trim() } else { return '(empty)' } }
    if ($vkLabel.ContainsKey($vk)) { return $vkLabel[$vk] }
    Get-KeyToken $vk
}

# A bindings file as lines plus, per input, its keys and the lines that set it.
function Read-BindText([string]$text) {
    $r = @{ Lines = New-Object 'Collections.Generic.List[string]'; Ending = "`n"; Trailing = $true; Actions = @{}
        Sens = 0.045; SensText = $null; SensLines = New-Object 'Collections.Generic.List[int]'; Bad = New-Object 'Collections.Generic.List[int]' }
    if ($text.Contains("`r`n")) { $r.Ending = "`r`n" }
    $r.Trailing = $text.EndsWith("`n")
    $body = if ($text.EndsWith("`r`n")) { $text.Substring(0, $text.Length - 2) } elseif ($r.Trailing) { $text.Substring(0, $text.Length - 1) } else { $text }
    if ($text.Length -gt 0) { foreach ($l in ($body -split "`r?`n")) { $r.Lines.Add($l) } }
    foreach ($a in $actions) {
        $r.Actions[$a.Name] = @{ Keys = New-Object 'Collections.Generic.List[string]'; Lines = New-Object 'Collections.Generic.List[int]'; Orig = ''; Suffix = '' }
    }
    for ($i = 0; $i -lt $r.Lines.Count; $i++) {
        $line = $r.Lines[$i]
        $hash = $line.IndexOf('#')
        $code = if ($hash -ge 0) { $line.Substring(0, $hash) } else { $line }
        $eq = $code.IndexOf('=')
        if ($eq -lt 0) {
            if ($code.Trim()) { $r.Bad.Add($i) }
            elseif ($line -match '^\s*#\s*([A-Za-z]+)\s*=\s*$' -and $actionNames.ContainsKey($Matches[1])) {
                $r.Actions[$actionNames[$Matches[1]]].Lines.Add($i)   # `# Name =`: not bound
            }
            continue
        }
        $name = $code.Substring(0, $eq).Trim()
        $value = $code.Substring($eq + 1)
        if ($name -eq 'Sensitivity') {
            $r.SensLines.Add($i)
            $s = 0.0
            if ([double]::TryParse($value.Trim(), [Globalization.NumberStyles]::Float, $invariant, [ref]$s) -and $s -gt 0 -and -not [double]::IsInfinity($s)) {
                $r.Sens = $s; $r.SensText = $value.Trim()
            } else { $r.Bad.Add($i) }
            continue
        }
        if (-not $actionNames.ContainsKey($name)) { $r.Bad.Add($i); continue }
        $act = $r.Actions[$actionNames[$name]]
        if ($act.Lines.Count -eq 0 -and $hash -ge 0) { $act.Suffix = ' ' + $line.Substring($hash) }
        $act.Lines.Add($i)
        $ok = $true
        foreach ($t in $value.Split(',')) { $act.Keys.Add($t.Trim()); if ($null -eq (Get-Vk $t)) { $ok = $false } }
        if (-not $ok) { $r.Bad.Add($i) }
    }
    foreach ($a in $r.Actions.Values) { $a.Orig = $a.Keys -join ', ' }
    $r
}

$bind = @{}
$bindState = @{ Action = $null; Index = -1; SwallowUp = $false; Note = ''; NoteBad = $false; Bom = $false; Exists = $false }
function Import-Binds {
    $text = ''
    $bindState.Exists = Test-Path -LiteralPath $bindPath
    $from = if ($bindState.Exists) { $bindPath } elseif (Test-Path -LiteralPath $bindDefaults) { $bindDefaults } else { $null }
    if ($from) {
        $bytes = [IO.File]::ReadAllBytes($from)
        $bindState.Bom = ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF)
        $text = [IO.File]::ReadAllText($from)
    }
    $r = Read-BindText $text
    foreach ($k in @($r.Keys)) { $bind[$k] = $r[$k] }
    $ui.Sens.Minimum = [math]::Min(0.015, $bind.Sens)
    $ui.Sens.Maximum = [math]::Max(0.6, $bind.Sens)
    $ui.Sens.Value = $bind.Sens
    $ui.SensValue.Text = $bind.Sens.ToString('0.000', $invariant)
}
function Test-SensChanged { [math]::Abs($ui.Sens.Value - $bind.Sens) -gt 1e-9 }
function Test-BindsChanged {
    if (Test-SensChanged) { return $true }
    foreach ($a in $bind.Actions.Values) { if (($a.Keys -join ', ') -cne $a.Orig) { return $true } }
    $false
}
# The file's text with the changes: changed inputs take their first line (the rest of theirs dropped,
# as F1's KEY BINDINGS does) or a new line at the end; every other line is kept as it was.
function Get-BindText {
    $lines = New-Object 'Collections.Generic.List[string]' (, $bind.Lines)
    $drop = New-Object 'Collections.Generic.HashSet[int]'
    $append = New-Object 'Collections.Generic.List[string]'
    $edits = @()
    foreach ($a in $actions) {
        $act = $bind.Actions[$a.Name]
        if (($act.Keys -join ', ') -ceq $act.Orig) { continue }
        $new = if ($act.Keys.Count) { "$($a.Name) = $($act.Keys -join ', ')$($act.Suffix)" } else { "# $($a.Name) =" }
        $edits += , @($act.Lines, $new)
    }
    if (Test-SensChanged) { $edits += , @($bind.SensLines, "Sensitivity = $($ui.Sens.Value.ToString('0.000', $invariant))") }
    foreach ($e in $edits) {
        $at = $e[0]
        if ($at.Count) { $lines[$at[0]] = $e[1]; for ($i = 1; $i -lt $at.Count; $i++) { [void]$drop.Add($at[$i]) } }
        else { $append.Add($e[1]) }
    }
    $out = New-Object 'Collections.Generic.List[string]'
    for ($i = 0; $i -lt $lines.Count; $i++) { if (-not $drop.Contains($i)) { $out.Add($lines[$i]) } }
    $out.AddRange($append)
    $text = $out -join $bind.Ending
    if ($out.Count -and ($bind.Trailing -or $append.Count)) { $text += $bind.Ending }
    $text
}
function Save-Binds {
    $text = Get-BindText
    $dir = Split-Path $bindPath -Parent
    if ($dir) { New-Item -ItemType Directory -Force $dir | Out-Null }
    # One backup, before the first write over the file there is.
    if ((Test-Path -LiteralPath $bindPath) -and -not (Test-Path -LiteralPath "$bindPath.bak")) {
        Copy-Item -LiteralPath $bindPath -Destination "$bindPath.bak"
    }
    [IO.File]::WriteAllText($bindPath, $text, (New-Object Text.UTF8Encoding $bindState.Bom))
    Import-Binds
}

# Keys on more than one input (all inputs are live at once, so one key presses both): vk -> labels.
function Get-BindClashes {
    $on = @{}
    foreach ($a in $actions) {
        foreach ($t in $bind.Actions[$a.Name].Keys) {
            $vk = Get-Vk $t
            if ($null -eq $vk) { continue }
            if (-not $on.ContainsKey($vk)) { $on[$vk] = New-Object 'Collections.Generic.List[string]' }
            if (-not $on[$vk].Contains($a.Label)) { $on[$vk].Add($a.Label) }
        }
    }
    $clash = @{}
    foreach ($vk in $on.Keys) { if ($on[$vk].Count -gt 1) { $clash[$vk] = $on[$vk] } }
    $clash
}

$brush = [Windows.Media.BrushConverter]::new()
function Set-BindStatus([string]$text, [string]$color) {
    $ui.BindStatus.Text = $text
    $ui.BindStatus.Foreground = $brush.ConvertFromString($color)
}
function Update-BindStatus($clash) {
    $dot = "  $([char]0xB7)  "
    if ($null -eq $clash) { $clash = Get-BindClashes }
    if ($bindState.Action) {
        $label = ($actions | Where-Object Name -eq $bindState.Action).Label
        if ($bindState.Note) { Set-BindStatus $bindState.Note '#FF7A9A' }
        else { Set-BindStatus "${label}: press a key or mouse button${dot}Esc cancels" '#F2D7FF' }
        return
    }
    if ($bindState.Note) { Set-BindStatus $bindState.Note $(if ($bindState.NoteBad) { '#FF7A9A' } else { '#B5AFCC' }); return }
    if ($clash.Count) {
        $vk = @($clash.Keys)[0]
        Set-BindStatus "$(Get-KeyLabel (Get-KeyToken $vk)) is on both $($clash[$vk] -join ' and '): one press does both." '#FF7A9A'
        return
    }
    if ($bind.Bad.Count) {
        Set-BindStatus "Line $($bind.Bad[0] + 1) of bindings.ini is not one the game reads (mouse and keyboard stay off)." '#FF7A9A'
        return
    }
    if (Test-BindsChanged) { Set-BindStatus "Not saved yet${dot}SAVE writes bindings.ini" '#E4C9F5'; return }
    Set-BindStatus "Click a key to change it${dot}right-click removes it" '#6E6888'
}

function New-BindChip([string]$text, [string]$action, [int]$index, [string]$state) {
    $b = New-Object Windows.Controls.Button
    $b.Style = $window.FindResource('Chip')
    $b.Content = $text
    $b.Tag = $state
    $b.DataContext = @{ Action = $action; Index = $index }
    $b.ToolTip = if ($index -ge 0) { 'Click to change, right-click to remove' } else { 'Add a key' }
    $b.Add_Click($chipClick)
    $b.Add_MouseRightButtonUp($chipRemove)
    $b
}
# The list, made again after every change (twenty rows).
function Show-Binds {
    $clash = Get-BindClashes
    $ui.BindList.Children.Clear()
    $group = ''
    foreach ($a in $actions) {
        if ($a.Group -ne $group) {
            $group = $a.Group
            $h = New-Object Windows.Controls.TextBlock
            $h.Style = $window.FindResource('Section')
            $h.Text = ($group.ToCharArray() -join ' ')
            $h.Margin = if ($ui.BindList.Children.Count) { [Windows.Thickness]::new(0, 16, 0, 2) } else { [Windows.Thickness]::new(0, 10, 0, 2) }
            [void]$ui.BindList.Children.Add($h)
        }
        $act = $bind.Actions[$a.Name]
        $row = New-Object Windows.Controls.Border
        $row.BorderBrush = $brush.ConvertFromString('#2A2540')
        $row.BorderThickness = [Windows.Thickness]::new(0, 0, 0, 1)
        $row.Padding = [Windows.Thickness]::new(0, 5, 0, 5)
        $grid = New-Object Windows.Controls.Grid
        $c0 = New-Object Windows.Controls.ColumnDefinition; $c0.Width = [Windows.GridLength]::new(1, 'Star')
        $c1 = New-Object Windows.Controls.ColumnDefinition; $c1.Width = [Windows.GridLength]::Auto
        $grid.ColumnDefinitions.Add($c0); $grid.ColumnDefinitions.Add($c1)
        $left = New-Object Windows.Controls.StackPanel
        $left.Orientation = 'Horizontal'; $left.VerticalAlignment = 'Center'
        $t = New-Object Windows.Controls.TextBlock
        $t.Text = $a.Label; $t.FontSize = 13; $t.Foreground = $brush.ConvertFromString('#E4E0F5'); $t.VerticalAlignment = 'Center'
        [void]$left.Children.Add($t)
        if ($a.Pad -and $a.Pad -ne $a.Label) {
            $p = New-Object Windows.Controls.TextBlock
            $p.Text = $a.Pad; $p.FontSize = 10; $p.FontWeight = [Windows.FontWeights]::Bold; $p.Margin = [Windows.Thickness]::new(8, 1, 0, 0); $p.VerticalAlignment = 'Center'
            $p.Foreground = $brush.ConvertFromString('#5F5979')
            [void]$left.Children.Add($p)
        }
        [void]$grid.Children.Add($left)
        $chips = New-Object Windows.Controls.StackPanel
        $chips.Orientation = 'Horizontal'; $chips.VerticalAlignment = 'Center'
        [Windows.Controls.Grid]::SetColumn($chips, 1)
        $waiting = $bindState.Action -eq $a.Name
        for ($i = 0; $i -lt $act.Keys.Count; $i++) {
            $tok = $act.Keys[$i]
            $vk = Get-Vk $tok
            if ($waiting -and $bindState.Index -eq $i) { $chip = New-BindChip 'Press a key...' $a.Name $i 'capture' }
            else {
                $state = if ($null -eq $vk) { 'bad' } elseif ($clash.ContainsKey($vk)) { 'dup' } else { '' }
                $chip = New-BindChip (Get-KeyLabel $tok) $a.Name $i $state
            }
            [void]$chips.Children.Add($chip)
        }
        if ($waiting -and $bindState.Index -ge $act.Keys.Count) {
            [void]$chips.Children.Add((New-BindChip 'Press a key...' $a.Name $act.Keys.Count 'capture'))
        } elseif ($act.Keys.Count -lt 4) {
            if ($act.Keys.Count -eq 0) {
                $n = New-Object Windows.Controls.TextBlock
                $n.Text = 'not bound'; $n.FontSize = 12; $n.FontStyle = [Windows.FontStyles]::Italic; $n.Margin = [Windows.Thickness]::new(0, 0, 2, 0); $n.VerticalAlignment = 'Center'
                $n.Foreground = $brush.ConvertFromString('#6E6888')
                [void]$chips.Children.Add($n)
            }
            $add = New-BindChip '+' $a.Name -1 'add'
            $add.MinWidth = 30
            [void]$chips.Children.Add($add)
        }
        [void]$grid.Children.Add($chips)
        $row.Child = $grid
        [void]$ui.BindList.Children.Add($row)
    }
    Update-BindStatus $clash
}

function Stop-Capture {
    $bindState.Action = $null; $bindState.Index = -1; $bindState.Note = ''
    Show-Binds
}
# The key (as written) for the input waiting for one: replaces the chip clicked, or adds one.
function Set-CapturedKey([string]$token) {
    $act = $bind.Actions[$bindState.Action]
    $vk = Get-Vk $token
    if ($bindState.Index -ge 0 -and $bindState.Index -lt $act.Keys.Count) { $act.Keys[$bindState.Index] = $token }
    else { $act.Keys.Add($token) }
    # The same key twice on one input is the same as once.
    $seen = @{}
    for ($i = 0; $i -lt $act.Keys.Count; $i++) {
        $k = Get-Vk $act.Keys[$i]
        if ($null -ne $k -and $seen.ContainsKey($k)) { $act.Keys.RemoveAt($i); $i-- } else { $seen[$k] = $true }
    }
    Stop-Capture
}
# A key press as the game names the key, or a reason it cannot be bound.
function Get-PressedKey($e) {
    $k = $e.Key
    if ($k -eq [Windows.Input.Key]::System) { $k = $e.SystemKey }
    if ($k -eq [Windows.Input.Key]::ImeProcessed) { $k = $e.ImeProcessedKey }
    if ($k -eq [Windows.Input.Key]::DeadCharProcessed) { $k = $e.DeadCharProcessedKey }
    $vk = switch ($k.ToString()) {
        { $_ -in 'LeftShift', 'RightShift' } { 16; break }
        { $_ -in 'LeftCtrl', 'RightCtrl' } { 17; break }
        { $_ -in 'LeftAlt', 'RightAlt' } { 18; break }
        default { [Windows.Input.KeyInterop]::VirtualKeyFromKey($k) }
    }
    if ($vk -eq 0x70) { return @{ Why = 'F1 opens the game''s settings, so it cannot be bound. Press another key.' } }
    if ($vk -in 0x5B, 0x5C) { return @{ Why = 'The Windows key cannot be bound. Press another key.' } }
    if ($vk -le 0 -or $vk -ge 255 -or $vk -in 0x0E, 0x0F) { return @{ Why = "Unsupported key ($k). Press another key." } }
    @{ Token = Get-KeyToken $vk }
}

$chipClick = {
    param($s, $e)
    $d = $s.DataContext
    $bindState.Action = $d.Action
    $bindState.Index = if ($d.Index -ge 0) { $d.Index } else { $bind.Actions[$d.Action].Keys.Count }
    $bindState.Note = ''
    Show-Binds
}
$chipRemove = {
    param($s, $e)
    $e.Handled = $true
    if ($bindState.Action) { return }
    $d = $s.DataContext
    if ($d.Index -ge 0) { $bind.Actions[$d.Action].Keys.RemoveAt($d.Index); $bindState.Note = ''; Show-Binds }
}

function Show-Page([string]$name, [bool]$fade) {
    if ($name -ne 'settings' -and $name -ne 'controls') { $name = 'play' }
    $pages = @{ play = $ui.PlayPage; settings = $ui.SettingsPage; controls = $ui.ControlsPage }
    $tabs = @{ play = $ui.TabPlay; settings = $ui.TabSettings; controls = $ui.TabControls }
    foreach ($k in @($pages.Keys)) { if ($k -ne $name) { $pages[$k].Visibility = 'Collapsed' } }
    $shown = $pages[$name]
    $shown.Visibility = 'Visible'
    $tabs[$name].IsChecked = $true
    if ($name -ne 'controls' -and $bindState.Action) { Stop-Capture }
    if ($fade) {
        $anim = New-Object Windows.Media.Animation.DoubleAnimation(0.0, 1.0, (New-Object Windows.Duration ([TimeSpan]::FromMilliseconds(180))))
        $shown.BeginAnimation([Windows.UIElement]::OpacityProperty, $anim)
    }
}
Update-Summary

$changed = {
    Read-Choice
    Update-Summary
    try { Save-Choice } catch { }
}
foreach ($item in @($ui.FrameGen.Children) + @($ui.Dlss.Children)) { $item.Add_Checked($changed) }
$ui.Preload.Add_Checked($changed)
$ui.Preload.Add_Unchecked($changed)

# Show-Page also ticks the tab, so only switch (and fade) when that page is not already the one shown.
$ui.TabPlay.Add_Checked({ if ($ui.PlayPage.Visibility -ne 'Visible') { Show-Page 'play' $true } })
$ui.TabSettings.Add_Checked({ if ($ui.SettingsPage.Visibility -ne 'Visible') { Show-Page 'settings' $true } })
$ui.TabControls.Add_Checked({ if ($ui.ControlsPage.Visibility -ne 'Visible') { Show-Page 'controls' $true } })

# CONTROLS: read the file (nothing is written before SAVE), then the list.
try { Import-Binds } catch { $bindState.Note = "Could not read bindings.ini: $($_.Exception.Message)"; $bindState.NoteBad = $true }
Show-Binds
$ui.Sens.Add_ValueChanged({
    $ui.SensValue.Text = $ui.Sens.Value.ToString('0.000', $invariant)
    $bindState.Note = ''
    Update-BindStatus $null
})
# While an input waits for a key, the next key, mouse button or wheel notch is its key (and does
# nothing else); Esc cancels.
$window.Add_PreviewKeyDown({
    param($s, $e)
    if (-not $bindState.Action) { return }
    $e.Handled = $true
    if ($e.Key -eq [Windows.Input.Key]::Escape) { Stop-Capture; return }
    $k = Get-PressedKey $e
    if ($k.Why) { $bindState.Note = $k.Why; Update-BindStatus $null; return }
    Set-CapturedKey $k.Token
})
$window.Add_PreviewMouseDown({
    param($s, $e)
    if (-not $bindState.Action) { return }
    $e.Handled = $true
    $bindState.SwallowUp = $true
    $token = switch ($e.ChangedButton.ToString()) {
        'Left' { 'Mouse1' } 'Right' { 'Mouse2' } 'Middle' { 'Mouse3' } 'XButton1' { 'Mouse4' } 'XButton2' { 'Mouse5' }
    }
    if ($token) { Set-CapturedKey $token }
})
$window.Add_PreviewMouseUp({
    param($s, $e)
    if ($bindState.SwallowUp) { $bindState.SwallowUp = $false; $e.Handled = $true }
})
$window.Add_PreviewMouseWheel({
    param($s, $e)
    if (-not $bindState.Action) { return }
    $e.Handled = $true
    Set-CapturedKey $(if ($e.Delta -gt 0) { 'WheelUp' } else { 'WheelDown' })
})
$ui.BindSave.Add_Click({
    try {
        Save-Binds
        $bindState.Note = "Saved to $bindPath"; $bindState.NoteBad = $false
    } catch { $bindState.Note = "Could not save bindings.ini: $($_.Exception.Message)"; $bindState.NoteBad = $true }
    Show-Binds
})
if (-not (Test-Path -LiteralPath $bindDefaults)) { $ui.BindReset.IsEnabled = $false }
$ui.BindReset.Add_Click({
    $ui.BindButtons.Visibility = 'Collapsed'; $ui.BindStatus.Visibility = 'Collapsed'; $ui.ResetAsk.Visibility = 'Visible'
})
$ui.ResetNo.Add_Click({
    $ui.ResetAsk.Visibility = 'Collapsed'; $ui.BindButtons.Visibility = 'Visible'; $ui.BindStatus.Visibility = 'Visible'
})
# The defaults go into the list; the file is only written by SAVE (its comments and other lines kept).
$ui.ResetYes.Add_Click({
    $ui.ResetAsk.Visibility = 'Collapsed'; $ui.BindButtons.Visibility = 'Visible'; $ui.BindStatus.Visibility = 'Visible'
    try {
        $d = Read-BindText ([IO.File]::ReadAllText($bindDefaults))
        foreach ($a in $actions) {
            $keys = $bind.Actions[$a.Name].Keys
            $keys.Clear()
            foreach ($t in $d.Actions[$a.Name].Keys) { $keys.Add($t) }
        }
        $ui.Sens.Maximum = [math]::Max(0.6, $d.Sens)
        $ui.Sens.Value = $d.Sens
        $bindState.Note = "Defaults in the list. SAVE writes them to bindings.ini."; $bindState.NoteBad = $false
    } catch { $bindState.Note = "Could not read bindings.txt: $($_.Exception.Message)"; $bindState.NoteBad = $true }
    Show-Binds
})
$window.Add_MouseLeftButtonDown({ try { $window.DragMove() } catch { } })
$ui.Close.Add_Click({ $window.Close() })
$ui.Minimize.Add_Click({ $window.WindowState = 'Minimized' })
$ui.TileSettings.Add_Click({ Show-Page 'settings' $true })
$ui.TileControls.Add_Click({ Show-Page 'controls' $true })
$ui.Play.Add_Click({
    Read-Choice
    Save-Choice

    $dlss = if ($choice.Dlss -eq 'DLAA') { 'dlaa' } else { $choice.Dlss.ToLower() }
    $args_ = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$play`"", '-Exe', "`"$exe`"", '-Build', 'release',
        '-Res', '1440', '-Dlss', $dlss, '-NoMenu')
    # Off here still starts with frame generation made ready, so F1 turns it on and off while playing
    # (a run started without it needs a restart for that).
    if ($choice.FrameGen -ne 'Off') { $args_ += @('-FrameGen', '-FrameGenX', $choice.FrameGen.TrimEnd('x')) } else { $args_ += '-FrameGenReady' }
    if ($choice.Preload) { $args_ += '-Preload' }
    Start-Process powershell -ArgumentList $args_ -WorkingDirectory $repo -WindowStyle Minimized
    $window.Close()
})

if ($env:VICTORY_LAUNCHER_SNAPSHOT) {
    # A picture of the window instead of the window (to check how it looks).
    Show-Page $env:VICTORY_LAUNCHER_PAGE $false
    $root = $window.Content
    $root.Measure([Windows.Size]::new($window.Width, $window.Height))
    $root.Arrange([Windows.Rect]::new(0, 0, $window.Width, $window.Height))
    $root.UpdateLayout()
    $bmp = [Windows.Media.Imaging.RenderTargetBitmap]::new([int]$window.Width, [int]$window.Height, 96, 96, [Windows.Media.PixelFormats]::Pbgra32)
    $bmp.Render($root)
    $png = [Windows.Media.Imaging.PngBitmapEncoder]::new()
    $png.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($bmp))
    $out = [IO.File]::Create($env:VICTORY_LAUNCHER_SNAPSHOT)
    $png.Save($out)
    $out.Dispose()
    return
}
[void]$window.ShowDialog()
