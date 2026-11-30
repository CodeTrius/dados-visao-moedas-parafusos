namespace MoedaParafusoVision;

public sealed class CameraFrameEventArgs : EventArgs
{
    public required byte[] Buffer { get; init; }
    public required int Width { get; init; }
    public required int Height { get; init; }
    public required int RowStride { get; init; }
    public required int PixelStride { get; init; }
    public required int RotationDegrees { get; init; }
}

public sealed class CameraAnalysisView : View
{
    public static readonly BindableProperty IsRunningProperty = BindableProperty.Create(
        nameof(IsRunning), typeof(bool), typeof(CameraAnalysisView), false);

    public bool IsRunning
    {
        get => (bool)GetValue(IsRunningProperty);
        set => SetValue(IsRunningProperty, value);
    }

    public static readonly BindableProperty AnalysisResolutionProperty = BindableProperty.Create(
        nameof(AnalysisResolution), typeof(string), typeof(CameraAnalysisView), "640x480");

    public string AnalysisResolution
    {
        get => (string)GetValue(AnalysisResolutionProperty);
        set => SetValue(AnalysisResolutionProperty, value);
    }

    public event EventHandler<CameraFrameEventArgs>? FrameReady;

    internal void RaiseFrame(CameraFrameEventArgs args) => FrameReady?.Invoke(this, args);
}
