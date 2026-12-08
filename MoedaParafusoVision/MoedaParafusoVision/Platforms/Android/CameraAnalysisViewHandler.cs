#if ANDROID
using Android.Util;
using AndroidX.Camera.Core;
using AndroidX.Camera.Lifecycle;
using AndroidX.Camera.View;
using AndroidX.Core.Content;
using AndroidX.Lifecycle;
using Java.Util.Concurrent;
using Microsoft.Maui.Handlers;

namespace MoedaParafusoVision.Platforms.Android;

public sealed class CameraAnalysisViewHandler
    : ViewHandler<CameraAnalysisView, PreviewView>
{
    public static readonly IPropertyMapper<CameraAnalysisView, CameraAnalysisViewHandler> Mapper =
        new PropertyMapper<CameraAnalysisView, CameraAnalysisViewHandler>(ViewMapper)
        {
            [nameof(CameraAnalysisView.IsRunning)] = MapIsRunning,
            [nameof(CameraAnalysisView.AnalysisResolution)] = MapAnalysisResolution
        };

    private ProcessCameraProvider? _cameraProvider;
    private ImageAnalysis? _imageAnalysis;
    private IExecutorService? _analysisExecutor;
    private FrameAnalyzer? _analyzer;
    private byte[] _frameBuffer = Array.Empty<byte>();
    private bool _starting;
    private int _generation;

    public CameraAnalysisViewHandler() : base(Mapper)
    {
    }

    protected override PreviewView CreatePlatformView() => new(Context);

    private static void MapIsRunning(
        CameraAnalysisViewHandler handler, CameraAnalysisView view)
    {
        if (view.IsRunning)
            handler.StartCamera();
        else
            handler.StopCamera();
    }

    private static void MapAnalysisResolution(
        CameraAnalysisViewHandler handler, CameraAnalysisView view)
    {
        if (!view.IsRunning)
            return;

        handler.StopCamera();
        handler.StartCamera();
    }

    private void StartCamera()
    {
        if (_starting || _cameraProvider is not null || PlatformView is null)
            return;

        var generation = ++_generation;
        var future = ProcessCameraProvider.GetInstance(Context)
            ?? throw new InvalidOperationException("CameraX nao disponibilizou o provider.");
        var mainExecutor = ContextCompat.GetMainExecutor(Context)
            ?? throw new InvalidOperationException("Executor principal Android indisponivel.");
        _starting = true;
        future.AddListener(new Java.Lang.Runnable(() =>
        {
            try
            {
                if (generation != _generation || VirtualView is null || PlatformView is null || !VirtualView.IsRunning)
                    return;

                var provider = future.Get() as ProcessCameraProvider
                    ?? throw new InvalidOperationException("CameraX provider invalido.");
                var analysisExecutor = Executors.NewSingleThreadExecutor()
                    ?? throw new InvalidOperationException("Executor de analise indisponivel.");
                _cameraProvider = provider;
                _analysisExecutor = analysisExecutor;

                var preview = new Preview.Builder().Build()
                    ?? throw new InvalidOperationException("Preview CameraX indisponivel.");
                preview.SetSurfaceProvider(mainExecutor, PlatformView.SurfaceProvider);

                var rotation = (int)(PlatformView.Display?.Rotation ??
                    global::Android.Views.SurfaceOrientation.Rotation0);
                var imageAnalysis = new ImageAnalysis.Builder()
                    .SetTargetRotation(rotation)
                    .SetOutputImageFormat(ImageAnalysis.OutputImageFormatRgba8888)
                    .SetBackpressureStrategy(ImageAnalysis.StrategyKeepOnlyLatest)
                    .Build() ?? throw new InvalidOperationException("ImageAnalysis indisponivel.");
                _imageAnalysis = imageAnalysis;
                var requestedResolution = ParseResolution(VirtualView.AnalysisResolution);
                _analyzer = new FrameAnalyzer(
                    Analyze, requestedResolution.Width, requestedResolution.Height);
                imageAnalysis.SetAnalyzer(analysisExecutor, _analyzer);

                var lifecycleOwner = Platform.CurrentActivity as ILifecycleOwner
                    ?? throw new InvalidOperationException("Activity Android sem LifecycleOwner.");

                provider.UnbindAll();
                provider.BindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DefaultBackCamera!,
                    preview,
                    imageAnalysis);
            }
            catch (Exception ex)
            {
                if (generation == _generation)
                {
                    StopCamera();
                    Log.Warn("CameraAnalysis", $"Falha ao iniciar câmera: {ex.GetType().Name}");
                }
            }
            finally
            {
                if (generation == _generation)
                    _starting = false;
            }
        }), mainExecutor);
    }

    private static (int Width, int Height) ParseResolution(string? value)
    {
        var parts = value?.Split('x', StringSplitOptions.TrimEntries);
        if (parts is { Length: 2 } &&
            int.TryParse(parts[0], out int width) &&
            int.TryParse(parts[1], out int height) &&
            width > 0 && height > 0)
        {
            return (width, height);
        }

        return (640, 480);
    }

    private void StopCamera()
    {
        ++_generation;
        _starting = false;
        _imageAnalysis?.ClearAnalyzer();
        _cameraProvider?.UnbindAll();
        _imageAnalysis = null;
        _cameraProvider = null;
        _analyzer?.Dispose();
        _analyzer = null;

        if (_analysisExecutor is not null)
        {
            _analysisExecutor.Shutdown();
            _analysisExecutor = null;
        }
    }

    private void Analyze(IImageProxy? image)
    {
        if (image is null)
            return;

        try
        {
            var planes = image.GetPlanes();
            if (planes is null || planes.Length == 0 || planes[0] is null)
                return;

            var plane = planes[0];
            var buffer = plane.Buffer;
            if (buffer is null)
                return;
            int length = buffer.Remaining();
            if (_frameBuffer.Length < length)
                _frameBuffer = new byte[length];

            buffer.Rewind();
            buffer.Get(_frameBuffer, 0, length);

            VirtualView.RaiseFrame(new CameraFrameEventArgs
            {
                Buffer = _frameBuffer,
                Width = image.Width,
                Height = image.Height,
                RowStride = plane.RowStride,
                PixelStride = plane.PixelStride,
                RotationDegrees = image.ImageInfo?.RotationDegrees ?? 0
            });
        }
        finally
        {
            image.Close();
        }
    }

    protected override void DisconnectHandler(PreviewView platformView)
    {
        StopCamera();
        base.DisconnectHandler(platformView);
    }

    private sealed class FrameAnalyzer : Java.Lang.Object, ImageAnalysis.IAnalyzer
    {
        private readonly Action<IImageProxy?> _analyze;
        private readonly global::Android.Util.Size _defaultTargetResolution;

        public FrameAnalyzer(Action<IImageProxy?> analyze, int width, int height)
        {
            _analyze = analyze;
            _defaultTargetResolution = new global::Android.Util.Size(width, height);
        }

        public global::Android.Util.Size? DefaultTargetResolution =>
            _defaultTargetResolution;

        public int TargetCoordinateSystem => ImageAnalysis.CoordinateSystemOriginal;

        public void Analyze(IImageProxy? image) => _analyze(image);

        public void UpdateTransform(global::Android.Graphics.Matrix? matrix)
        {
        }
    }
}
#endif
