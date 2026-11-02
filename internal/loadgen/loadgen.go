package loadgen

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/metrics"
	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/prompt"
	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/workload"
)

type Config struct {
	Target        string
	Model         string
	CharsPerToken float64
	SLO           workload.SLO
	Timeout       time.Duration
	AbandonFactor float64
	AbandonFloor  float64
	Progress      func(done, total int)
}

type Result struct {
	Sent     float64 `json:"sent"`
	TTFT     float64 `json:"ttft"`
	TPOT     float64 `json:"tpot"`
	Tokens   int     `json:"tokens"`
	Status   int     `json:"status"`
	Backend  string  `json:"backend"`
	Input    int     `json:"input_tokens"`
	Output   int     `json:"output_tokens"`
	Prompt   int     `json:"server_prompt_tokens"`
	TimedOut bool    `json:"timed_out,omitempty"`
	Err      string  `json:"error,omitempty"`
	TTFTSLO  float64 `json:"ttft_slo"`
}

type Report struct {
	Requests   int            `json:"requests"`
	OK         int            `json:"ok"`
	Rejected   int            `json:"rejected"`
	TimedOut   int            `json:"timed_out"`
	Failed     int            `json:"failed"`
	Good       int            `json:"good"`
	Attainment float64        `json:"attainment"`
	TTFT       metrics.Dist   `json:"ttft"`
	TPOT       metrics.Dist   `json:"tpot"`
	Duration   float64        `json:"duration_s"`
	OutputTPS  float64        `json:"output_tps"`
	Backends   map[string]int `json:"backends"`
	Results    []Result       `json:"-"`
}

func Run(ctx context.Context, cfg Config, w *workload.Workload) (*Report, error) {
	if cfg.CharsPerToken <= 0 {
		cfg.CharsPerToken = 4
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 10 * time.Minute
	}
	if cfg.AbandonFactor <= 0 {
		cfg.AbandonFactor, cfg.AbandonFloor = 4, 30
	}
	blockBytes := max(1, int(math.Round(float64(w.BlockTokens)*cfg.CharsPerToken)))
	client := &http.Client{Timeout: cfg.Timeout, Transport: &http.Transport{MaxIdleConnsPerHost: 1024, DisableCompression: true}}
	results := make([]Result, len(w.Items))
	start := time.Now()
	t0 := w.Items[0].Arrival
	var wg sync.WaitGroup
	var mu sync.Mutex
	done := 0
	for i := range w.Items {
		it := w.Items[i]
		at := start.Add(time.Duration((it.Arrival - t0) * float64(time.Second)))
		select {
		case <-ctx.Done():
			wg.Wait()
			return summarize(results[:i], time.Since(start).Seconds(), cfg), ctx.Err()
		case <-time.After(time.Until(at)):
		}
		wg.Add(1)
		go func(i int, it workload.Item) {
			defer wg.Done()
			text := synth(it, w.BlockTokens, blockBytes, cfg.CharsPerToken)
			slo := cfg.SLO.TTFT(it.Input)
			abandon := time.Duration(math.Max(cfg.AbandonFloor, cfg.AbandonFactor*slo) * float64(time.Second))
			sent := time.Since(start).Seconds()
			r := send(ctx, client, cfg, text, it.Output, abandon)
			r.Sent = sent
			r.Input = it.Input
			r.Output = it.Output
			r.TTFTSLO = slo
			results[i] = r
			mu.Lock()
			done++
			if cfg.Progress != nil {
				cfg.Progress(done, len(w.Items))
			}
			mu.Unlock()
		}(i, it)
	}
	wg.Wait()
	return summarize(results, time.Since(start).Seconds(), cfg), nil
}

func synth(it workload.Item, traceBlock, blockBytes int, cpt float64) []byte {
	full := min(it.Input/traceBlock, len(it.Hashes))
	var b bytes.Buffer
	b.Grow(int(float64(it.Input)*cpt) + blockBytes)
	for i := 0; i < full; i++ {
		prompt.Fill(&b, it.Hashes[i], blockBytes)
	}
	tail := int(math.Round(float64(it.Input-full*traceBlock) * cpt))
	if tail > 0 {
		prompt.Fill(&b, uint64(it.ID)*0x9e3779b97f4a7c15+0x1234567, tail)
	}
	return b.Bytes()
}

func send(ctx context.Context, client *http.Client, cfg Config, text []byte, maxTokens int, abandon time.Duration) Result {
	body, _ := json.Marshal(map[string]any{
		"model":          cfg.Model,
		"messages":       []any{map[string]any{"role": "user", "content": string(text)}},
		"max_tokens":     maxTokens,
		"stream":         true,
		"ignore_eos":     true,
		"stream_options": map[string]any{"include_usage": true},
	})
	var res Result
	rctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var gaveUp atomic.Bool
	timer := time.AfterFunc(abandon, func() {
		gaveUp.Store(true)
		cancel()
	})
	defer timer.Stop()
	req, err := http.NewRequestWithContext(rctx, http.MethodPost, cfg.Target+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		res.Err = err.Error()
		return res
	}
	req.Header.Set("Content-Type", "application/json")
	begin := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		res.TimedOut = gaveUp.Load()
		res.Err = err.Error()
		return res
	}
	defer resp.Body.Close()
	res.Status = resp.StatusCode
	res.Backend = resp.Header.Get("X-Abyss-Backend")
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		res.Err = string(bytes.TrimSpace(msg))
		return res
	}
	var first, last time.Time
	chunks, completion := 0, 0
	rd := bufio.NewReader(resp.Body)
	for {
		line, err := rd.ReadBytes('\n')
		if bytes.HasPrefix(line, []byte("data:")) {
			payload := bytes.TrimSpace(line[5:])
			if !bytes.Equal(payload, []byte("[DONE]")) {
				var c struct {
					Choices []struct {
						Delta struct {
							Content   string `json:"content"`
							Reasoning string `json:"reasoning_content"`
						} `json:"delta"`
					} `json:"choices"`
					Usage *struct {
						Prompt     int `json:"prompt_tokens"`
						Completion int `json:"completion_tokens"`
					} `json:"usage"`
				}
				if json.Unmarshal(payload, &c) == nil {
					if c.Usage != nil {
						res.Prompt = c.Usage.Prompt
						completion = c.Usage.Completion
					}
					if len(c.Choices) > 0 && (c.Choices[0].Delta.Content != "" || c.Choices[0].Delta.Reasoning != "") {
						now := time.Now()
						if first.IsZero() {
							first = now
							timer.Stop()
						}
						last = now
						chunks++
					}
				}
			}
		}
		if err != nil {
			break
		}
	}
	if first.IsZero() {
		res.TimedOut = gaveUp.Load()
		res.Err = "no tokens received"
		return res
	}
	res.Tokens = max(chunks, completion)
	res.TTFT = first.Sub(begin).Seconds()
	if res.Tokens > 1 {
		res.TPOT = last.Sub(first).Seconds() / float64(res.Tokens-1)
	}
	return res
}

func summarize(rs []Result, dur float64, cfg Config) *Report {
	rep := &Report{Requests: len(rs), Duration: dur, Backends: map[string]int{}, Results: rs}
	var ttft, tpot []float64
	var out int
	for _, r := range rs {
		switch {
		case r.Status == http.StatusTooManyRequests:
			rep.Rejected++
			continue
		case r.TimedOut:
			rep.TimedOut++
			continue
		case r.Status != http.StatusOK || r.Err != "":
			rep.Failed++
			continue
		}
		rep.OK++
		rep.Backends[r.Backend]++
		ttft = append(ttft, r.TTFT)
		if r.Tokens > 1 {
			tpot = append(tpot, r.TPOT)
		}
		out += r.Tokens
		if r.TTFT <= r.TTFTSLO && cfg.SLO.TPOTMet(r.TPOT, r.Tokens) {
			rep.Good++
		}
	}
	sort.Float64s(ttft)
	rep.TTFT = metrics.NewDist(ttft)
	rep.TPOT = metrics.NewDist(tpot)
	if rep.Requests > 0 {
		rep.Attainment = float64(rep.Good) / float64(rep.Requests)
	}
	if dur > 0 {
		rep.OutputTPS = float64(out) / dur
	}
	return rep
}

func (r *Report) String() string {
	var b bytes.Buffer
	fmt.Fprintf(&b, "requests %d  ok %d  rejected %d  abandoned %d  failed %d  duration %.1fs\n", r.Requests, r.OK, r.Rejected, r.TimedOut, r.Failed, r.Duration)
	fmt.Fprintf(&b, "SLO attainment %.1f%%  output %.0f tok/s\n", 100*r.Attainment, r.OutputTPS)
	fmt.Fprintf(&b, "TTFT p50 %.0fms  p90 %.0fms  p99 %.0fms\n", 1000*r.TTFT.P50, 1000*r.TTFT.P90, 1000*r.TTFT.P99)
	fmt.Fprintf(&b, "TPOT p50 %.1fms  p90 %.1fms  p99 %.1fms\n", 1000*r.TPOT.P50, 1000*r.TPOT.P90, 1000*r.TPOT.P99)
	var names []string
	for k := range r.Backends {
		names = append(names, k)
	}
	sort.Strings(names)
	for _, k := range names {
		name := k
		if name == "" {
			name = "(direct)"
		}
		fmt.Fprintf(&b, "  %-14s %d\n", name, r.Backends[k])
	}
	return b.String()
}
