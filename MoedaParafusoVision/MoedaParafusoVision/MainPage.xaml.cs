using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace MoedaParafusoVision;

public partial class MainPage : ContentPage
{
    private const int InputSize = 640;
    private const int NumClasses = 5;
    private const float ConfThreshold = 0.45f;
    private const float NmsThreshold = 0.45f;

    private static readonly string[] ClassNames =
        { "1 real", "10 cent", "25 cent", "5 cent", "50 cent" };
    private static readonly decimal[] ClassValues =
        { 1.00m, 0.10m, 0.25m, 0.05m, 0.50m };
    private static readonly float[] NormLookup = BuildNormLookup();
    private static readonly CameraResolutionOption[] ResolutionOptions =
    {
        new(640, 480, "640 × 480 — rápida"),
        new(1280, 720, "1280 × 720 — equilibrada"),
        new(1280, 960, "1280 × 960 — mais detalhes"),
        new(1920, 1080, "1920 × 1080 — alta qualidade")
    };

    private static readonly AiModelOption[] AiModelOptions =
    {
        new("yolov8n", "best.onnx", "YOLOv8n — atual"),
        new("yolo26n", "yolo26n_moedas.onnx", "YOLO26n — rápido/recomendado"),
        new("yolo11n", "yolo11n_moedas.onnx", "YOLO11n — equilibrado"),
        new("yolov10n", "yolov10n_moedas.onnx", "YOLOv10n — NMS-free"),
        new("yolov8s", "yolov8s_moedas.onnx", "YOLOv8s — mais preciso/lento")
    };

    private readonly DenseTensor<float> _inputTensor;
    private readonly NamedOnnxValue[] _inputs;
    private readonly DetectionOverlay _overlay = new();
    private InferenceSession? _session;
    private bool _modelOk;
    private string _engine = "CPU";
    private int _processing;
    private int _perfCounter;
    private int _redChannelOffset = -1;
    private int _greenChannelOffset = -1;
    private int _blueChannelOffset = -1;
    private readonly List<DetectionTrack> _detectionTracks = new();
    private int _trackingFrame;
    private int _trackingWidth;
    private int _trackingHeight;
    private bool _highAccuracy;
    private bool? _landscapeLayout;
    private bool _initializingModelPicker;
    private string _activeModelKey = "yolov8n";
    private string _activeModelLabel = "YOLOv8n";

    public MainPage()
    {
        InitializeComponent();
        _inputTensor = new DenseTensor<float>(
            new float[3 * InputSize * InputSize],
            new[] { 1, 3, InputSize, InputSize });
        _inputs = new[] { NamedOnnxValue.CreateFromTensor("images", _inputTensor) };
        overlayView.Drawable = _overlay;
        cameraView.FrameReady += CameraView_FrameReady;
        resolutionPicker.ItemsSource = ResolutionOptions;
        string savedResolution = Preferences.Default.Get("camera_analysis_resolution", "640x480");
        int selectedIndex = Array.FindIndex(ResolutionOptions,
            option => option.Value == savedResolution);
        resolutionPicker.SelectedIndex = selectedIndex >= 0 ? selectedIndex : 0;
        modelPicker.ItemsSource = AiModelOptions;
        string savedModel = Preferences.Default.Get("camera_ai_model", "yolov8n");
        int modelIndex = Array.FindIndex(AiModelOptions, option => option.Key == savedModel);
        _initializingModelPicker = true;
        modelPicker.SelectedIndex = modelIndex >= 0 ? modelIndex : 0;
        _initializingModelPicker = false;
        _highAccuracy = Preferences.Default.Get("camera_high_accuracy", true);
        accuracySwitch.IsToggled = _highAccuracy;
        _ = LoadModelAsync((AiModelOption)modelPicker.SelectedItem);
    }

    private void ResolutionPicker_SelectedIndexChanged(object? sender, EventArgs e)
    {
        if (resolutionPicker.SelectedItem is not CameraResolutionOption option)
            return;

        cameraView.AnalysisResolution = option.Value;
        Preferences.Default.Set("camera_analysis_resolution", option.Value);
        statusLabel.Text = $"Alterando câmera para {option.Width}x{option.Height}...";
    }

    private void AccuracySwitch_Toggled(object? sender, ToggledEventArgs e)
    {
        _highAccuracy = e.Value;
        Preferences.Default.Set("camera_high_accuracy", e.Value);
        _detectionTracks.Clear();
    }

    private void ModelPicker_SelectedIndexChanged(object? sender, EventArgs e)
    {
        if (_initializingModelPicker ||
            modelPicker.SelectedItem is not AiModelOption option ||
            option.Key == _activeModelKey)
        {
            return;
        }

        Preferences.Default.Set("camera_ai_model", option.Key);
        _ = LoadModelAsync(option);
    }

    protected override void OnSizeAllocated(double width, double height)
    {
        base.OnSizeAllocated(width, height);
        if (width <= 0 || height <= 0)
            return;

        bool landscape = width > height;
        if (_landscapeLayout == landscape)
            return;

        _landscapeLayout = landscape;
        rootGrid.RowDefinitions.Clear();
        rootGrid.ColumnDefinitions.Clear();

        if (landscape)
        {
            rootGrid.RowDefinitions.Add(new RowDefinition(GridLength.Star));
            rootGrid.ColumnDefinitions.Add(new ColumnDefinition(GridLength.Star));
            rootGrid.ColumnDefinitions.Add(new ColumnDefinition(
                new GridLength(Math.Clamp(width * 0.26, 260, 300))));
            Grid.SetRow(cameraContainer, 0);
            Grid.SetColumn(cameraContainer, 0);
            Grid.SetRow(resultPanel, 0);
            Grid.SetColumn(resultPanel, 1);
            resultPanel.Padding = 12;
            Shell.SetNavBarIsVisible(this, false);
        }
        else
        {
            rootGrid.RowDefinitions.Add(new RowDefinition(GridLength.Star));
            rootGrid.RowDefinitions.Add(new RowDefinition(GridLength.Auto));
            rootGrid.ColumnDefinitions.Add(new ColumnDefinition(GridLength.Star));
            Grid.SetRow(cameraContainer, 0);
            Grid.SetColumn(cameraContainer, 0);
            Grid.SetRow(resultPanel, 1);
            Grid.SetColumn(resultPanel, 0);
            resultPanel.Padding = 16;
            Shell.SetNavBarIsVisible(this, true);
        }
    }

    private static float[] BuildNormLookup()
    {
        var table = new float[256];
        for (int i = 0; i < table.Length; i++)
            table[i] = i / 255f;
        return table;
    }

    private async Task LoadModelAsync(AiModelOption option)
    {
        try
        {
            MainThread.BeginInvokeOnMainThread(() =>
                statusLabel.Text = $"Carregando {option.Label}...");

            string cachePath = Path.Combine(FileSystem.CacheDirectory, option.FileName);
            using (var source = await FileSystem.OpenAppPackageFileAsync(option.FileName))
            using (var destination = File.Create(cachePath))
                await source.CopyToAsync(destination);

            var loaded = await Task.Run(() => CreateInferenceSession(cachePath));
            _modelOk = false;
            while (Volatile.Read(ref _processing) != 0)
                await Task.Delay(20);

            var previousSession = _session;
            _session = loaded.Session;
            _engine = loaded.Engine;
            _activeModelKey = option.Key;
            _activeModelLabel = option.Label.Split('—')[0].Trim();
            _detectionTracks.Clear();
            _modelOk = true;
            previousSession?.Dispose();

            MainThread.BeginInvokeOnMainThread(() =>
                statusLabel.Text = $"{_activeModelLabel} carregado ({_engine}).");
        }
        catch (Exception ex)
        {
            Preferences.Default.Set("camera_ai_model", _activeModelKey);
            MainThread.BeginInvokeOnMainThread(() =>
            {
                statusLabel.Text = $"{option.Label}: modelo ainda não instalado.";
                int activeIndex = Array.FindIndex(
                    AiModelOptions,
                    candidate => candidate.Key == _activeModelKey);
                _initializingModelPicker = true;
                modelPicker.SelectedIndex = Math.Max(0, activeIndex);
                _initializingModelPicker = false;
            });
            Debug.WriteLine($"Erro ao carregar {option.FileName}: {ex.Message}");
            if (_session is null && option.Key != AiModelOptions[0].Key)
                await LoadModelAsync(AiModelOptions[0]);
        }
    }

    private static (InferenceSession Session, string Engine) CreateInferenceSession(string modelPath)
    {
        try
        {
            using var options = new SessionOptions
            {
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
            };
            options.AppendExecutionProvider_Nnapi();
            return (new InferenceSession(modelPath, options), "NNAPI");
        }
        catch (Exception nnapiException)
        {
            Debug.WriteLine($"NNAPI off: {nnapiException.Message}");
            using var options = new SessionOptions
            {
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                IntraOpNumThreads = Math.Clamp(Environment.ProcessorCount / 2, 1, 4)
            };
            return (new InferenceSession(modelPath, options), "CPU");
        }
    }

    protected override async void OnAppearing()
    {
        base.OnAppearing();
        var permission = await Permissions.CheckStatusAsync<Permissions.Camera>();
        if (permission != PermissionStatus.Granted)
            permission = await Permissions.RequestAsync<Permissions.Camera>();

        if (permission != PermissionStatus.Granted)
        {
            statusLabel.Text = "Permissao de camera negada.";
            await DisplayAlertAsync("Permissao", "E necessario permitir a camera.", "OK");
            return;
        }

        cameraView.IsRunning = true;
    }

    private void CameraView_FrameReady(object? sender, CameraFrameEventArgs frame)
    {
        if (!_modelOk || _session is null ||
            Interlocked.CompareExchange(ref _processing, 1, 0) != 0)
            return;

        try
        {
            var result = ProcessFrame(frame);
            MainThread.BeginInvokeOnMainThread(() =>
            {
                _overlay.Update(result.Detections, result.FrameWidth, result.FrameHeight);
                overlayView.Invalidate();
                countLabel.Text = result.CountText;
                totalLabel.Text = result.TotalText;
                statusLabel.Text = result.TimingText;
            });
        }
        catch (Exception ex)
        {
            Debug.WriteLine($"Erro IA: {ex}");
            MainThread.BeginInvokeOnMainThread(() => statusLabel.Text = $"Erro: {ex.Message}");
        }
        finally
        {
            Volatile.Write(ref _processing, 0);
        }
    }

    private FrameResult ProcessFrame(CameraFrameEventArgs frame)
    {
        var stopwatch = Stopwatch.StartNew();
        var transform = FillInputTensor(frame);
        long prepMilliseconds = stopwatch.ElapsedMilliseconds;
        stopwatch.Restart();

        List<Detection> boxes;
        using (var results = _session!.Run(_inputs))
        {
            var output = results.First().AsTensor<float>();
            boxes = DecodeOutput(output, transform);
        }
        long inferenceMilliseconds = stopwatch.ElapsedMilliseconds;
        stopwatch.Restart();

        var detections = NonMaxSuppression(boxes, NmsThreshold);
        detections = StabilizeDetections(
            detections,
            transform.Width,
            transform.Height,
            frame);
        var counts = new int[NumClasses];
        foreach (var detection in detections)
            counts[detection.ClassId]++;

        decimal total = 0m;
        var parts = new List<string>();
        for (int classId = 0; classId < NumClasses; classId++)
        {
            if (counts[classId] == 0)
                continue;

            parts.Add($"{ClassNames[classId]}: {counts[classId]}");
            total += counts[classId] * ClassValues[classId];
        }

        long postMilliseconds = stopwatch.ElapsedMilliseconds;
        string timing = $"{_activeModelLabel} {_engine} CameraX {transform.Width}x{transform.Height} | " +
            $"prep:{prepMilliseconds} IA:{inferenceMilliseconds} post:{postMilliseconds}";

        if (Interlocked.Increment(ref _perfCounter) % 10 == 0)
            Console.WriteLine($"MOEDA_PERF {timing}");

        return new FrameResult
        {
            Detections = detections,
            FrameWidth = transform.Width,
            FrameHeight = transform.Height,
            CountText = parts.Count > 0 ? string.Join("  |  ", parts) : "Nenhuma moeda",
            TotalText = $"Total: R$ {total:0.00}",
            TimingText = timing
        };
    }

    private InputTransform FillInputTensor(CameraFrameEventArgs frame)
    {
        int rotation = ((frame.RotationDegrees % 360) + 360) % 360;
        bool swapsAxes = rotation is 90 or 270;
        int logicalWidth = swapsAxes ? frame.Height : frame.Width;
        int logicalHeight = swapsAxes ? frame.Width : frame.Height;

        float scale = Math.Min((float)InputSize / logicalWidth, (float)InputSize / logicalHeight);
        int resizedWidth = Math.Clamp((int)MathF.Round(logicalWidth * scale), 1, InputSize);
        int resizedHeight = Math.Clamp((int)MathF.Round(logicalHeight * scale), 1, InputSize);
        int padLeft = (InputSize - resizedWidth) / 2;
        int padTop = (InputSize - resizedHeight) / 2;

        Span<float> tensor = _inputTensor.Buffer.Span;
        int planeSize = InputSize * InputSize;
        int greenOffset = planeSize;
        int blueOffset = planeSize * 2;
        var lookup = NormLookup;
        var source = frame.Buffer;
        float paddingValue = lookup[114];
        tensor.Fill(paddingValue);

        EnsureChannelOffsets(frame);

        for (int resizedY = 0; resizedY < resizedHeight; resizedY++)
        {
            int logicalY = resizedY * logicalHeight / resizedHeight;
            int outputY = padTop + resizedY;
            for (int resizedX = 0; resizedX < resizedWidth; resizedX++)
            {
                int logicalX = resizedX * logicalWidth / resizedWidth;
                int sourceX;
                int sourceY;

                switch (rotation)
                {
                    case 90:
                        sourceX = logicalY;
                        sourceY = frame.Height - 1 - logicalX;
                        break;
                    case 180:
                        sourceX = frame.Width - 1 - logicalX;
                        sourceY = frame.Height - 1 - logicalY;
                        break;
                    case 270:
                        sourceX = frame.Width - 1 - logicalY;
                        sourceY = logicalX;
                        break;
                    default:
                        sourceX = logicalX;
                        sourceY = logicalY;
                        break;
                }

                int sourceIndex = sourceY * frame.RowStride + sourceX * frame.PixelStride;
                int outputX = padLeft + resizedX;
                int outputIndex = outputY * InputSize + outputX;

                tensor[outputIndex] = lookup[source[sourceIndex + _redChannelOffset]];
                tensor[greenOffset + outputIndex] = lookup[source[sourceIndex + _greenChannelOffset]];
                tensor[blueOffset + outputIndex] = lookup[source[sourceIndex + _blueChannelOffset]];
            }
        }

        return new InputTransform(
            logicalWidth,
            logicalHeight,
            padLeft,
            padTop,
            (float)resizedWidth / logicalWidth,
            (float)resizedHeight / logicalHeight);
    }

    private void EnsureChannelOffsets(CameraFrameEventArgs frame)
    {
        if (_redChannelOffset >= 0)
            return;

        var source = frame.Buffer;
        int firstOpaque = 0;
        int lastOpaque = 0;
        int sampleStep = Math.Max(1, frame.Height / 32);
        int sampledRows = 0;

        for (int y = 0; y < frame.Height && sampledRows < 32; y += sampleStep, sampledRows++)
        {
            int rowStart = y * frame.RowStride;
            for (int sample = 1; sample <= 16; sample++)
            {
                int x = sample * frame.Width / 17;
                int index = rowStart + x * frame.PixelStride;
                if (source[index] == 255)
                    firstOpaque++;
                if (source[index + 3] == 255)
                    lastOpaque++;
            }
        }

        bool alphaFirst = firstOpaque >= lastOpaque;
        _redChannelOffset = alphaFirst ? 1 : 0;
        _greenChannelOffset = alphaFirst ? 2 : 1;
        _blueChannelOffset = alphaFirst ? 3 : 2;
        Debug.WriteLine($"CameraX pixels: {(alphaFirst ? "ARGB bytes" : "RGBA bytes")}");
    }

    private struct FrameResult
    {
        public required List<Detection> Detections;
        public int FrameWidth;
        public int FrameHeight;
        public required string CountText;
        public required string TotalText;
        public required string TimingText;
    }

    private sealed record CameraResolutionOption(int Width, int Height, string Label)
    {
        public string Value => $"{Width}x{Height}";
        public override string ToString() => Label;
    }

    private sealed record AiModelOption(string Key, string FileName, string Label)
    {
        public override string ToString() => Label;
    }

    private struct Detection
    {
        public int X, Y, W, H;
        public int ClassId;
        public float Score;
        public float Score0, Score1, Score2, Score3, Score4;

        public readonly float GetClassScore(int classId) => classId switch
        {
            0 => Score0,
            1 => Score1,
            2 => Score2,
            3 => Score3,
            4 => Score4,
            _ => 0f
        };

        public void SetClassScore(int classId, float score)
        {
            switch (classId)
            {
                case 0: Score0 = score; break;
                case 1: Score1 = score; break;
                case 2: Score2 = score; break;
                case 3: Score3 = score; break;
                case 4: Score4 = score; break;
            }
        }
    }

    private sealed class DetectionTrack
    {
        public int X, Y, W, H;
        public int LastSeenFrame;
        public int MatchedFrame;
        public int PreciseAttempts;
        public bool HasPreciseClass;
        public readonly float[] Scores = new float[NumClasses];
    }

    private readonly record struct InputTransform(
        int Width,
        int Height,
        int PadX,
        int PadY,
        float ScaleX,
        float ScaleY);

    private static List<Detection> DecodeOutput(Tensor<float> output, InputTransform transform)
    {
        if (output.Dimensions.Length == 3 && output.Dimensions[2] == 6)
            return DecodeEndToEndOutput(output, transform);

        var detections = new List<Detection>();
        int boxCount = output.Dimensions[2];
        float[] data = output.ToArray();

        for (int index = 0; index < boxCount; index++)
        {
            float bestScore = 0f;
            int bestClass = 0;
            for (int classId = 0; classId < NumClasses; classId++)
            {
                float score = data[(4 + classId) * boxCount + index];
                if (score > bestScore)
                {
                    bestScore = score;
                    bestClass = classId;
                }
            }

            if (bestScore < ConfThreshold)
                continue;

            float centerX = data[index];
            float centerY = data[boxCount + index];
            float width = data[boxCount * 2 + index];
            float height = data[boxCount * 3 + index];
            float left = Math.Clamp(
                (centerX - width / 2 - transform.PadX) / transform.ScaleX,
                0,
                transform.Width);
            float top = Math.Clamp(
                (centerY - height / 2 - transform.PadY) / transform.ScaleY,
                0,
                transform.Height);
            float right = Math.Clamp(
                (centerX + width / 2 - transform.PadX) / transform.ScaleX,
                0,
                transform.Width);
            float bottom = Math.Clamp(
                (centerY + height / 2 - transform.PadY) / transform.ScaleY,
                0,
                transform.Height);

            if (right - left < 2 || bottom - top < 2)
                continue;

            detections.Add(new Detection
            {
                X = (int)left,
                Y = (int)top,
                W = (int)(right - left),
                H = (int)(bottom - top),
                ClassId = bestClass,
                Score = bestScore,
                Score0 = data[4 * boxCount + index],
                Score1 = data[5 * boxCount + index],
                Score2 = data[6 * boxCount + index],
                Score3 = data[7 * boxCount + index],
                Score4 = data[8 * boxCount + index]
            });
        }

        return detections;
    }

    private static List<Detection> DecodeEndToEndOutput(
        Tensor<float> output,
        InputTransform transform)
    {
        var detections = new List<Detection>();
        int detectionCount = output.Dimensions[1];
        float[] data = output.ToArray();

        for (int index = 0; index < detectionCount; index++)
        {
            int offset = index * 6;
            float score = data[offset + 4];
            int classId = (int)data[offset + 5];
            if (score < ConfThreshold || classId < 0 || classId >= NumClasses)
                continue;

            float left = Math.Clamp(
                (data[offset] - transform.PadX) / transform.ScaleX,
                0,
                transform.Width);
            float top = Math.Clamp(
                (data[offset + 1] - transform.PadY) / transform.ScaleY,
                0,
                transform.Height);
            float right = Math.Clamp(
                (data[offset + 2] - transform.PadX) / transform.ScaleX,
                0,
                transform.Width);
            float bottom = Math.Clamp(
                (data[offset + 3] - transform.PadY) / transform.ScaleY,
                0,
                transform.Height);
            if (right - left < 2 || bottom - top < 2)
                continue;

            var detection = new Detection
            {
                X = (int)left,
                Y = (int)top,
                W = (int)(right - left),
                H = (int)(bottom - top),
                ClassId = classId,
                Score = score
            };
            detection.SetClassScore(classId, score);
            detections.Add(detection);
        }

        return detections;
    }

    private static List<Detection> NonMaxSuppression(List<Detection> detections, float threshold)
    {
        var result = new List<Detection>();
        var ordered = detections.OrderByDescending(detection => detection.Score).ToList();
        while (ordered.Count > 0)
        {
            var best = ordered[0];
            result.Add(best);
            ordered.RemoveAt(0);
            // Cada regiao representa uma unica moeda: elimina caixas sobrepostas
            // mesmo quando propostas diferentes escolheram classes distintas.
            ordered.RemoveAll(candidate => IoU(best, candidate) > threshold);
        }

        return result;
    }

    private bool TryClassifyCrop(
        CameraFrameEventArgs frame,
        Detection detection,
        out Detection refined)
    {
        refined = detection;
        int rotation = ((frame.RotationDegrees % 360) + 360) % 360;
        bool swapsAxes = rotation is 90 or 270;
        int logicalWidth = swapsAxes ? frame.Height : frame.Width;
        int logicalHeight = swapsAxes ? frame.Width : frame.Height;

        if (detection.W < 16 || detection.H < 16 ||
            (detection.W > logicalWidth * 0.85f && detection.H > logicalHeight * 0.85f))
        {
            return false;
        }

        int cropSize = Math.Clamp(
            (int)MathF.Round(Math.Max(detection.W, detection.H) * 1.30f),
            32,
            Math.Min(logicalWidth, logicalHeight));
        int centerX = detection.X + detection.W / 2;
        int centerY = detection.Y + detection.H / 2;
        int cropLeft = Math.Clamp(centerX - cropSize / 2, 0, logicalWidth - cropSize);
        int cropTop = Math.Clamp(centerY - cropSize / 2, 0, logicalHeight - cropSize);

        Span<float> tensor = _inputTensor.Buffer.Span;
        int planeSize = InputSize * InputSize;
        int greenOffset = planeSize;
        int blueOffset = planeSize * 2;
        var lookup = NormLookup;
        var source = frame.Buffer;

        for (int outputY = 0; outputY < InputSize; outputY++)
        {
            int logicalY = cropTop + outputY * cropSize / InputSize;
            for (int outputX = 0; outputX < InputSize; outputX++)
            {
                int logicalX = cropLeft + outputX * cropSize / InputSize;
                int sourceX;
                int sourceY;

                switch (rotation)
                {
                    case 90:
                        sourceX = logicalY;
                        sourceY = frame.Height - 1 - logicalX;
                        break;
                    case 180:
                        sourceX = frame.Width - 1 - logicalX;
                        sourceY = frame.Height - 1 - logicalY;
                        break;
                    case 270:
                        sourceX = frame.Width - 1 - logicalY;
                        sourceY = logicalX;
                        break;
                    default:
                        sourceX = logicalX;
                        sourceY = logicalY;
                        break;
                }

                int sourceIndex = sourceY * frame.RowStride + sourceX * frame.PixelStride;
                int outputIndex = outputY * InputSize + outputX;
                tensor[outputIndex] = lookup[source[sourceIndex + _redChannelOffset]];
                tensor[greenOffset + outputIndex] = lookup[source[sourceIndex + _greenChannelOffset]];
                tensor[blueOffset + outputIndex] = lookup[source[sourceIndex + _blueChannelOffset]];
            }
        }

        using var results = _session!.Run(_inputs);
        var output = results.First().AsTensor<float>();
        if (output.Dimensions.Length == 3 && output.Dimensions[2] == 6)
            return TryReadEndToEndCrop(output, detection, out refined);

        int boxCount = output.Dimensions[2];
        float[] data = output.ToArray();
        int selectedIndex = -1;
        float selectedRank = 0f;

        for (int index = 0; index < boxCount; index++)
        {
            float centerOutputX = data[index];
            float centerOutputY = data[boxCount + index];
            float boxWidth = data[boxCount * 2 + index];
            float boxHeight = data[boxCount * 3 + index];
            if (centerOutputX < 64 || centerOutputX > 576 ||
                centerOutputY < 64 || centerOutputY > 576 ||
                boxWidth < 80 || boxHeight < 80)
            {
                continue;
            }

            float bestScore = 0f;
            for (int classId = 0; classId < NumClasses; classId++)
                bestScore = Math.Max(bestScore, data[(4 + classId) * boxCount + index]);

            float centerPenalty =
                (Math.Abs(centerOutputX - InputSize / 2f) +
                 Math.Abs(centerOutputY - InputSize / 2f)) / InputSize * 0.12f;
            float sizeBonus = Math.Min(boxWidth, boxHeight) / InputSize * 0.05f;
            float rank = bestScore - centerPenalty + sizeBonus;
            if (rank > selectedRank)
            {
                selectedRank = rank;
                selectedIndex = index;
            }
        }

        if (selectedIndex < 0)
            return false;

        refined.Score0 = data[4 * boxCount + selectedIndex];
        refined.Score1 = data[5 * boxCount + selectedIndex];
        refined.Score2 = data[6 * boxCount + selectedIndex];
        refined.Score3 = data[7 * boxCount + selectedIndex];
        refined.Score4 = data[8 * boxCount + selectedIndex];
        refined.ClassId = 0;
        refined.Score = refined.Score0;
        for (int classId = 1; classId < NumClasses; classId++)
        {
            float classScore = refined.GetClassScore(classId);
            if (classScore > refined.Score)
            {
                refined.ClassId = classId;
                refined.Score = classScore;
            }
        }

        Console.WriteLine(
            $"MOEDA_REFINE {ClassNames[detection.ClassId]} {detection.Score:0.00} -> " +
            $"{ClassNames[refined.ClassId]} {refined.Score:0.00}");
        return refined.Score >= 0.35f;
    }

    private static bool TryReadEndToEndCrop(
        Tensor<float> output,
        Detection original,
        out Detection refined)
    {
        refined = original;
        float[] data = output.ToArray();
        int detectionCount = output.Dimensions[1];
        int selectedIndex = -1;
        float selectedRank = 0f;

        for (int index = 0; index < detectionCount; index++)
        {
            int offset = index * 6;
            float left = data[offset];
            float top = data[offset + 1];
            float right = data[offset + 2];
            float bottom = data[offset + 3];
            float score = data[offset + 4];
            float centerX = (left + right) / 2f;
            float centerY = (top + bottom) / 2f;
            float width = right - left;
            float height = bottom - top;
            if (centerX < 64 || centerX > 576 ||
                centerY < 64 || centerY > 576 ||
                width < 80 || height < 80)
            {
                continue;
            }

            float centerPenalty =
                (Math.Abs(centerX - InputSize / 2f) +
                 Math.Abs(centerY - InputSize / 2f)) / InputSize * 0.12f;
            float sizeBonus = Math.Min(width, height) / InputSize * 0.05f;
            float rank = score - centerPenalty + sizeBonus;
            if (rank > selectedRank)
            {
                selectedRank = rank;
                selectedIndex = index;
            }
        }

        if (selectedIndex < 0)
            return false;

        int selectedOffset = selectedIndex * 6;
        int classId = (int)data[selectedOffset + 5];
        float selectedScore = data[selectedOffset + 4];
        if (classId < 0 || classId >= NumClasses)
            return false;

        refined.Score0 = refined.Score1 = refined.Score2 = refined.Score3 = refined.Score4 = 0;
        refined.ClassId = classId;
        refined.Score = selectedScore;
        refined.SetClassScore(classId, selectedScore);
        Console.WriteLine(
            $"MOEDA_REFINE {ClassNames[original.ClassId]} {original.Score:0.00} -> " +
            $"{ClassNames[refined.ClassId]} {refined.Score:0.00}");
        return selectedScore >= 0.35f;
    }

    private List<Detection> StabilizeDetections(
        List<Detection> detections,
        int frameWidth,
        int frameHeight,
        CameraFrameEventArgs frame)
    {
        if (_trackingWidth != frameWidth || _trackingHeight != frameHeight)
        {
            _detectionTracks.Clear();
            _trackingFrame = 0;
            _trackingWidth = frameWidth;
            _trackingHeight = frameHeight;
        }

        int frameNumber = ++_trackingFrame;
        var stabilized = new List<Detection>(detections.Count);

        foreach (var current in detections.OrderByDescending(detection => detection.Score))
        {
            DetectionTrack? bestTrack = null;
            float bestIou = 0.25f;

            foreach (var track in _detectionTracks)
            {
                if (track.MatchedFrame == frameNumber)
                    continue;

                var trackBox = new Detection
                {
                    X = track.X,
                    Y = track.Y,
                    W = track.W,
                    H = track.H
                };
                float iou = IoU(trackBox, current);
                if (iou > bestIou)
                {
                    bestIou = iou;
                    bestTrack = track;
                }
            }

            if (bestTrack is null)
            {
                var initialDetection = current;
                bool hasPreciseClass = false;
                if (_highAccuracy &&
                    TryClassifyCrop(frame, current, out var refinedDetection) &&
                    refinedDetection.Score >= 0.85f)
                {
                    initialDetection = refinedDetection;
                    hasPreciseClass = true;
                }

                bestTrack = new DetectionTrack
                {
                    PreciseAttempts = _highAccuracy ? 1 : 0,
                    HasPreciseClass = hasPreciseClass
                };
                for (int classId = 0; classId < NumClasses; classId++)
                    bestTrack.Scores[classId] = initialDetection.GetClassScore(classId);
                _detectionTracks.Add(bestTrack);
            }
            else
            {
                bool acceptedPreciseClass = false;
                if (_highAccuracy && !bestTrack.HasPreciseClass &&
                    bestTrack.PreciseAttempts < 3)
                {
                    bestTrack.PreciseAttempts++;
                    if (TryClassifyCrop(frame, current, out var refinedDetection) &&
                        refinedDetection.Score >= 0.85f)
                    {
                        for (int classId = 0; classId < NumClasses; classId++)
                            bestTrack.Scores[classId] = refinedDetection.GetClassScore(classId);
                        bestTrack.HasPreciseClass = true;
                        acceptedPreciseClass = true;
                    }
                }

                if (!bestTrack.HasPreciseClass && !acceptedPreciseClass)
                {
                    const float currentFrameWeight = 0.28f;
                    const float historyWeight = 1f - currentFrameWeight;
                    for (int classId = 0; classId < NumClasses; classId++)
                    {
                        bestTrack.Scores[classId] =
                            bestTrack.Scores[classId] * historyWeight +
                            current.GetClassScore(classId) * currentFrameWeight;
                    }
                }
            }

            bestTrack.X = current.X;
            bestTrack.Y = current.Y;
            bestTrack.W = current.W;
            bestTrack.H = current.H;
            bestTrack.LastSeenFrame = frameNumber;
            bestTrack.MatchedFrame = frameNumber;

            int stableClass = 0;
            float stableScore = bestTrack.Scores[0];
            for (int classId = 1; classId < NumClasses; classId++)
            {
                if (bestTrack.Scores[classId] > stableScore)
                {
                    stableClass = classId;
                    stableScore = bestTrack.Scores[classId];
                }
            }

            var result = current;
            result.ClassId = stableClass;
            result.Score = stableScore;
            stabilized.Add(result);
        }

        _detectionTracks.RemoveAll(track => frameNumber - track.LastSeenFrame > 5);
        return stabilized;
    }

    private static float IoU(Detection first, Detection second)
    {
        int left = Math.Max(first.X, second.X);
        int top = Math.Max(first.Y, second.Y);
        int right = Math.Min(first.X + first.W, second.X + second.W);
        int bottom = Math.Min(first.Y + first.H, second.Y + second.H);
        int intersection = Math.Max(0, right - left) * Math.Max(0, bottom - top);
        int union = first.W * first.H + second.W * second.H - intersection;
        return union <= 0 ? 0 : (float)intersection / union;
    }

    private sealed class DetectionOverlay : IDrawable
    {
        private IReadOnlyList<Detection> _detections = Array.Empty<Detection>();
        private int _frameWidth;
        private int _frameHeight;

        public void Update(IReadOnlyList<Detection> detections, int frameWidth, int frameHeight)
        {
            _detections = detections;
            _frameWidth = frameWidth;
            _frameHeight = frameHeight;
        }

        public void Draw(ICanvas canvas, RectF dirtyRect)
        {
            if (_frameWidth <= 0 || _frameHeight <= 0)
                return;

            float scale = Math.Max(dirtyRect.Width / _frameWidth, dirtyRect.Height / _frameHeight);
            float offsetX = (dirtyRect.Width - _frameWidth * scale) / 2f;
            float offsetY = (dirtyRect.Height - _frameHeight * scale) / 2f;

            canvas.SaveState();
            canvas.ClipRectangle(dirtyRect);
            canvas.StrokeColor = Colors.Lime;
            canvas.StrokeSize = 3;
            canvas.FontColor = Colors.Yellow;
            canvas.FontSize = 14;

            foreach (var detection in _detections)
            {
                float x = offsetX + detection.X * scale;
                float y = offsetY + detection.Y * scale;
                float width = detection.W * scale;
                float height = detection.H * scale;
                canvas.DrawRectangle(x, y, width, height);

                string label = $"{ClassNames[detection.ClassId]} {(int)(detection.Score * 100)}%";
                canvas.DrawString(label, x + 4, Math.Max(0, y - 22),
                    Math.Max(1, dirtyRect.Width - x - 4), 20,
                    HorizontalAlignment.Left, VerticalAlignment.Center);
            }

            canvas.RestoreState();
        }
    }

    protected override void OnDisappearing()
    {
        cameraView.IsRunning = false;
        base.OnDisappearing();
    }
}
