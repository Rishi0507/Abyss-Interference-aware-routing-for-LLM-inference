package policy

import "sort"

// autoCutoff sets the pool cutoff so the long pool gets its capacity share of
// recent prompt tokens (equal-load size-interval assignment).
type autoCutoff struct {
	window, every, warmup int
	lens                  []int
	next, seen            int
	cutoff                int
}

func newAutoCutoff() *autoCutoff {
	return &autoCutoff{window: 2000, every: 50, warmup: 200}
}

func (a *autoCutoff) ready() bool { return a.cutoff > 0 }

func (a *autoCutoff) observe(input int, share float64) {
	if len(a.lens) < a.window {
		a.lens = append(a.lens, input)
	} else {
		a.lens[a.next] = input
		a.next = (a.next + 1) % a.window
	}
	a.seen++
	if a.seen >= a.warmup && a.seen%a.every == 0 {
		a.cutoff = equalLoadCutoff(a.lens, share)
	}
}

// equalLoadCutoff returns the smallest length c such that prompts longer than
// c carry at most share of the tokens.
func equalLoadCutoff(lens []int, share float64) int {
	s := append([]int(nil), lens...)
	sort.Ints(s)
	total := 0
	for _, x := range s {
		total += x
	}
	tail := 0
	for i := len(s) - 1; i > 0; i-- {
		if float64(tail+s[i]) > share*float64(total) {
			return s[i]
		}
		tail += s[i]
	}
	return s[0]
}

func capacityShare(s *sita) float64 {
	var long, all float64
	for i, t := range s.ppt {
		all += 1 / t
		if s.pool[i] {
			long += 1 / t
		}
	}
	if all == 0 {
		return 0
	}
	return long / all
}
