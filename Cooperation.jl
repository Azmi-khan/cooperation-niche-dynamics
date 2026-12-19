#========================================================================================#
"""
Cooperation

Module Cooperation: A model of players interacting in an Iterated Prisoner's Dilemma (IPD)
using reactive strategies S(p, q) of varying reciprocation (p) and forgiveness (q).

Research Question:
	How does temptation to defect (T) interact with mutation rate (mu) to shape whether a
	mutating population of defectors constructs a mutually reciprocating cooperative niche?

Null Hypothesis (H0):
	The effect of temptation T on final mean reciprocation (p) and forgiveness (q) is
	independent of mutation rate mu (no T × mu interaction).

Alternative Hypothesis (H1):
	Temptation T and mutation rate mu interact: higher T shifts the mutation rate needed
	to escape defection and sustain reciprocating strategies across the T × mu grid.

Authors: Azmi Rehman Khan & Abdullah Aamir, 19/12/2026

"""
module Cooperation

using Random, LinearAlgebra, Statistics, CairoMakie

export Players, novak!, simulate!, mutate!, set!, avgstrategy, behaviour, show, present, demo

#-----------------------------------------------------------------------------------------
# Module types:
#-----------------------------------------------------------------------------------------
mutable struct Players
	payoff::Matrix{Float64}				# 2×2 PD payoff matrix [R S; T P]
	strategies::Vector{Vector{Float64}}	# Reactive strategies [p, q] ∈ (0, 1)²
	x::Vector{Float64}					# Strategy frequencies on the probability simplex
	novak::Matrix{Float64}				# N×N expected long-term payoff matrix

	function Players(A::AbstractMatrix{<:Real}=[4.0 0.0; 5.0 1.0], nstrategies::Int=10)
		size(A) == (2, 2) || throw(ArgumentError("Payoff matrix A must be 2×2."))
		nstrategies >= 2 || throw(ArgumentError("nstrategies must be at least 2."))

		M = Float64.(A)
		R, S, T, P = M[1, 1], M[1, 2], M[2, 1], M[2, 2]
		(T > R > P > S) || throw(ArgumentError("Payoff matrix must satisfy T > R > P > S."))
		(2R > T + S) || throw(ArgumentError("Iterated PD requires 2R > T + S."))

		eps_margin = 1e-3
		strategies = [eps_margin .+ (1.0 - 2 * eps_margin) .* rand(2) for _ in 1:nstrategies]
		x = fill(1.0 / nstrategies, nstrategies)

		players = new(M, strategies, x, zeros(Float64, nstrategies, nstrategies))
		novak!(players)
		return players
	end
end

#-----------------------------------------------------------------------------------------
# Core matrix & dynamics methods:
#-----------------------------------------------------------------------------------------
function novak!(players::Players)
	R, S, T, P = players.payoff[1, 1], players.payoff[1, 2], players.payoff[2, 1], players.payoff[2, 2]

	strat_mat = reduce(hcat, players.strategies)		# 2 × N matrix: row 1 = p, row 2 = q
	p = vec(strat_mat[1, :])
	q = vec(strat_mat[2, :])
	r = p .- q

	denom = 1.0 .- (r * r')
	s = clamp.((r * q' .+ q) ./ denom, 0.0, 1.0)

	players.novak = R .* (s .* s') .+
					S .* (s .* (1.0 .- s')) .+
					T .* ((1.0 .- s) .* s') .+
					P .* ((1.0 .- s) .* (1.0 .- s'))
	return players.novak
end

function simulate!(players::Players, ngenerations::Int=1; dt::Float64=0.4)
	ngenerations >= 1 || throw(ArgumentError("ngenerations must be >= 1."))
	dt > 0.0 || throw(ArgumentError("Time step dt must be strictly positive."))

	A = players.novak
	x = copy(players.x)

	for _ in 1:ngenerations
		f1 = A * x
		k1 = x .* (f1 .- dot(x, f1))

		x_mid = max.(x .+ 0.5 * dt .* k1, 0.0)
		s_mid = sum(x_mid)
		x_mid = s_mid > 0.0 ? (x_mid ./ s_mid) : fill(1.0 / length(x), length(x))

		f2 = A * x_mid
		k2 = x_mid .* (f2 .- dot(x_mid, f2))

		x = max.(x .+ dt .* k2, 0.0)
		s_new = sum(x)
		x = s_new > 0.0 ? (x ./ s_new) : fill(1.0 / length(x), length(x))
	end

	players.x = x
	return players.x
end

function mutate!(players::Players, mu::Float64=0.01)
	(0.0 <= mu < 1.0) || throw(ArgumentError("Mutation fraction mu must satisfy 0.0 <= mu < 1.0."))
	mu == 0.0 && return players.x

	n = length(players.x)
	nmut = clamp(ceil(Int, mu * n), 1, n - 1)
	weakest = sortperm(players.x)[1:nmut]

	eps_margin = 1e-3
	players.strategies[weakest] = [eps_margin .+ (1.0 - 2 * eps_margin) .* rand(2) for _ in 1:nmut]
	players.x[weakest] .= max(players.x[weakest[1]], 5e-3 / n)
	players.x ./= sum(players.x)

	novak!(players)
	return players.x
end

function set!(players::Players, strategy::AbstractVector{<:Real}, epsilon::Float64=0.01)
	length(strategy) == 2 || throw(ArgumentError("Strategy must be a 2-element vector [p, q]."))
	(0.0 < epsilon < 0.5) || throw(ArgumentError("epsilon must satisfy 0.0 < epsilon < 0.5."))

	nstrategies = length(players.x)
	base = Float64.(strategy)
	players.strategies = map(1:nstrategies) do _
		strat = base .+ epsilon .* (2.0 .* rand(2) .- 1.0)
		clamp.(strat, epsilon, 1.0 - epsilon)
	end
	players.x .= 1.0 / nstrategies
	novak!(players)
	return players
end

function avgstrategy(players::Players)
	strat_mat = reduce(hcat, players.strategies)		# 2 × N matrix
	return strat_mat * players.x						# 2-element vector [mean_p, mean_q]
end

#-----------------------------------------------------------------------------------------
# Classification & display methods:
#-----------------------------------------------------------------------------------------
const cutoff = 0.2

function behaviour(strategy::AbstractVector)
	p, q = strategy
	if q > 1 - cutoff
		return (p < cutoff) ? "Ctry" : ((p < 1 - cutoff) ? "Plac" : "AllC")
	elseif q > cutoff
		return (p < cutoff) ? "Xplt" : ((p < 1 - cutoff) ? "Gmbl" : "GTFT")
	else
		return (p < cutoff) ? "AllD" : ((p < 1 - cutoff) ? "STFT" : "RTFT")
	end
end

function show(players::Players, proportion::Real=1.0, bpause::Bool=false)
	proportion = clamp(Float64(proportion), 0.0, 1.0)
	ntoshow = ceil(Int, proportion * length(players.x))
	toshow = sortperm(players.x, rev=true)[1:ntoshow]
	for idx in toshow
		p, q = round.(players.strategies[idx]; digits=3)
		println("$(behaviour(players.strategies[idx])) (p=$(p), q=$(q)): $(round(players.x[idx]; digits=4))")
	end
	println()
	bpause && readline()
end

function moving_avg(v::Vector{Float64}, win::Int=9)
	n = length(v)
	half = win ÷ 2
	return [mean(v[max(1, i - half):min(n, i + half)]) for i in 1:n]
end

#-----------------------------------------------------------------------------------------
# Poster presentation methods (CairoMakie):
#-----------------------------------------------------------------------------------------
function present(
	histories::Dict{Tuple{Float64, Float64}, Vector{Vector{Float64}}},
	T_values::Vector{Float64},
	mu_values::Vector{Float64},
	final_p_grid::Matrix{Float64},
	sd_p_grid::Matrix{Float64}=zeros(size(final_p_grid)),
	trial_ps::Dict{Tuple{Float64, Float64}, Vector{Float64}}=Dict{Tuple{Float64, Float64}, Vector{Float64}}();
	ntrials::Int=50,
	nMutations::Int=600,
	nGenerations::Int=80,
	dt::Float64=0.4,
	filename::String="CooperationInfoSheet.pdf"
)
	fig = Figure(
		fontsize=13,
		regular="Helvetica",
		linewidth=3,
		size=(2040, 1240),
		figure_padding=(44, 44, 42, 42)
	)
	colgap!(fig.layout, 20)
	rowgap!(fig.layout, 14)

	present_title!(fig)
	present_context!(fig)
	present_problem!(fig)
	present_method!(fig, T_values, mu_values; ntrials=ntrials, nMutations=nMutations, nGenerations=nGenerations, dt=dt)
	present_results!(fig, T_values, mu_values, final_p_grid, sd_p_grid)
	present_implications!(fig)
	present_references!(fig)

	palette = Dict(5.0 => :blue, 6.5 => :darkorange, 7.5 => :crimson)
	mu_sorted = sort(mu_values)
	T_sorted = sort(T_values)

	# Middle column: side-by-side trajectory panels per mu
	mu_panels = GridLayout(fig[4:5, 2])
	colgap!(mu_panels, 14)
	axes_mu = Axis[]

	for (idx, mu_val) in enumerate(mu_sorted)
		ax = Axis(mu_panels[1, idx],
			title = "Trajectory: mu = $(mu_val)",
			xlabel = "Reciprocation (p)",
			ylabel = idx == 1 ? "Forgiveness (q)" : "",
			xgridvisible = true,
			ygridvisible = true,
			xtickformat = x -> string.(round.(x; digits=2)),
			ytickformat = y -> string.(round.(y; digits=2)),
			backgroundcolor = (:green, 0.06)
		)

		for T_val in T_sorted
			col = get(palette, T_val, :purple)
			traj = histories[(T_val, mu_val)]
			ps = moving_avg(first.(traj), 9)
			qs = moving_avg(last.(traj), 9)

			lines!(ax, ps, qs, color=col, linewidth=3.2, label="T=$(T_val)")
			scatter!(ax, [ps[1]], [qs[1]], color=col, marker=:circle, markersize=8)
			scatter!(ax, [ps[end]], [qs[end]], color=col, marker=:diamond, markersize=13,
				strokewidth=1.5, strokecolor=:black)
		end

		if idx == 1
			axislegend(ax, position=:lt, framevisible=true, backgroundcolor=(:white, 0.92))
		end
		push!(axes_mu, ax)
	end

	linkxaxes!(axes_mu...)
	linkyaxes!(axes_mu...)

	# Right column: heatmap on top, clean dual-panel/unoccluded histogram below
	right_panels = GridLayout(fig[4:5, 3])
	rowgap!(right_panels, 18)

	heat_ax = Axis(right_panels[1, 1],
		title = "T × mu Interaction (Final Mean p ± SD)",
		xlabel = "Mutation Rate (mu)",
		ylabel = "Temptation (T)",
		xticks = (1:length(mu_sorted), string.(mu_sorted)),
		yticks = (1:length(T_sorted), string.(T_sorted))
	)

	cmax = max(0.35, maximum(final_p_grid) * 1.15)
	heatmap!(heat_ax, 1:length(mu_sorted), 1:length(T_sorted), permutedims(final_p_grid),
		colormap = :YlGnBu, colorrange = (0.0, cmax))

	for i in 1:length(T_sorted), j in 1:length(mu_sorted)
		mval = round(final_p_grid[i, j]; digits=2)
		sval = round(sd_p_grid[i, j]; digits=2)
		txt_col = final_p_grid[i, j] > (0.62 * cmax) ? :white : :black
		label_txt = sval > 0.0 ? "$(mval) (±$(sval))" : string(mval)
		text!(heat_ax, j, i, text=label_txt, align=(:center, :center), color=txt_col, fontsize=13)
	end

	hist_grid = GridLayout(right_panels[2, 1])
	colgap!(hist_grid, 10)
	hist_axes = Axis[]

	if !isempty(trial_ps)
		hist_cols = [:slateblue, :coral]
		for (j, mu_val) in enumerate(mu_sorted)
			vals = Float64[]
			for T_val in T_sorted
				append!(vals, get(trial_ps, (T_val, mu_val), Float64[]))
			end
			hax = Axis(hist_grid[1, j],
				title = "Final p (mu=$(mu_val))",
				xlabel = "p",
				ylabel = j == 1 ? "Trials" : "",
				xticks = 0.0:0.5:1.0,
				backgroundcolor = (:green, 0.05)
			)
			hist!(hax, vals, bins=0.0:0.1:1.0, color=(hist_cols[mod1(j, 2)], 0.75),
				strokecolor=:black, strokewidth=0.9)
			vlines!(hax, [mean(vals)], color=:black, linestyle=:dash, linewidth=2.0)
			xlims!(hax, 0.0, 1.0)
			push!(hist_axes, hax)
		end
		linkyaxes!(hist_axes...)
	end

	colsize!(fig.layout, 1, Relative(0.24))
	colsize!(fig.layout, 2, Relative(0.45))
	colsize!(fig.layout, 3, Relative(0.31))

	save(filename, fig)
	println("Saved poster to $(filename)")
	return fig
end

function present_title!(fig)
	Label(fig[1, 1:2], fontsize=21, justification=:left, halign=:left, color=:darkgreen, font=:bold,
		text = "Mutation Drives Escape from Defection—Regardless of Temptation"
	)
	Label(fig[2, 1:2], fontsize=14, justification=:left, halign=:left, color=:darkgreen, font=:italic,
		text = "Game dynamics study | Azmi Rehman Khan & Abdullah Aamir | HSWT, 19.12.2026"
	)
end

function present_context!(fig)
	Box(fig[1:2, 3], cornerradius=10, color=:darkgreen, strokecolor=:darkgreen, strokewidth=2)
	Label(fig[1:2, 3], fontsize=11.5, justification=:left, halign=:left, padding=10, color=:white,
		text = "Tested: 3×2 factorial IPD grid (T × mu) from near-AllD.\n" *
			"H0: T effect on final p, q is independent of mu.\n" *
			"H1: T × mu interaction alters escape & bimodality."
	)
end

function present_problem!(fig)
	Box(fig[3, 1], cornerradius=10, color=:royalblue4, strokecolor=:darkgreen, strokewidth=2)
	Label(fig[3, 1], fontsize=12, justification=:left, halign=:left, padding=10, color=:white,
		text = "Problem & Hypotheses:\n" *
			"Higher T rewards exploiting forgiving players;\n" *
			"mu controls novelty & turnover.\n" *
			"H0: No T × mu interaction on final p, q.\n" *
			"H1: T × mu shifts niche escape & stability."
	)
end

function present_method!(fig, T_values, mu_values; ntrials=50, nMutations=600, nGenerations=80, dt=0.4)
	Box(fig[3, 2:3], cornerradius=10, color=:royalblue4, strokecolor=:darkgreen, strokewidth=2)
	Label(fig[3, 2:3], fontsize=12.5, justification=:left, halign=:left, padding=10, color=:white,
		text = "Experimental Design & Method:\n" *
			"Tested T in $(T_values) (R=4, P=1, S=0, 2R > T+S) × mu in $(mu_values), N = 50 strategies, $(ntrials) trials/cell.\n" *
			"Init near AllD (p, q ~ 0.075); alternates weakest-strategy mutate!(mu) with $(nGenerations) RK2 replicator steps\n" *
			"(dt = $(dt)) over $(nMutations) cycles using Nowak's matrix. Histograms show per-mu bimodality (dashed = mean)."
	)
end

function present_results!(fig, T_values, mu_values, final_p_grid, sd_p_grid)
	lines_out = String[]
	for (i, T_val) in enumerate(T_values)
		vals = join(["mu=$(mu_values[j]): $(round(final_p_grid[i, j]; digits=2))±$(round(sd_p_grid[i, j]; digits=2))" for j in eachindex(mu_values)], ", ")
		push!(lines_out, "- T=$(T_val): $(vals)")
	end
	t_spread = round.(final_p_grid[end, :] .- final_p_grid[1, :]; digits=2)
	inter_diff = round(maximum(t_spread) - minimum(t_spread); digits=2)

	Box(fig[4, 1], cornerradius=10, color=:firebrick4, strokecolor=:darkgreen, strokewidth=2)
	Label(fig[4, 1], fontsize=11, justification=:left, halign=:left, padding=10, color=:white,
		text = "Results (Final p ± SD):\n" *
			join(lines_out, "\n") * "\n" *
			"T spread by mu: $(t_spread) | |Δp|: $(inter_diff)\n" *
			"Bimodal split: defectors vs. ~0.9–1.0."
	)
end

function present_implications!(fig)
	Box(fig[5, 1], cornerradius=10, color=:firebrick4, strokecolor=:darkgreen, strokewidth=2)
	Label(fig[5, 1], fontsize=12, justification=:left, halign=:left, padding=10, color=:white,
		text = "Implications:\n" *
			"Higher mu lifts mean p across all T, while\n" *
			"wide SDs reflect split basins (escape vs.\n" *
			"AllD), supporting partial H1 / nuance."
	)
end

function present_references!(fig)
	Box(fig[6, 1:3], cornerradius=10, color=(:lime, 0.35), strokecolor=:darkgreen, strokewidth=2)
	Label(fig[6, 1:3], font="Times New Roman", fontsize=13.5, justification=:left, halign=:left,
		padding=10, color=:black,
		text = "Authors: Azmi Rehman Khan & Abdullah Aamir  |  " *
			"Refs: Laland (2024) New Scientist 264(3520): 26-29; Nowak (2006) Evolutionary Dynamics; " *
			"Puentedura (2007) Baldwin effect; Wilson & Wilson (2007) New Scientist 196(2628): 42-46."
	)
end

#-----------------------------------------------------------------------------------------
# Experiment & Demo driver:
#-----------------------------------------------------------------------------------------
function demo(
	ntrials::Int=50;
	T_values::Vector{Float64}=[5.0, 6.5, 7.5],
	mu_values::Vector{Float64}=[0.005, 0.10],
	nMutations::Int=600,
	nGenerations::Int=80,
	dt::Float64=0.4,
	seed::Int=42,
)
	ntrials >= 1 || throw(ArgumentError("ntrials must be >= 1."))
	isempty(T_values) && throw(ArgumentError("T_values must not be empty."))
	isempty(mu_values) && throw(ArgumentError("mu_values must not be empty."))
	all(m -> 0.0 <= m < 1.0, mu_values) || throw(ArgumentError("All mu_values must satisfy 0.0 <= mu < 1.0."))

	Random.seed!(seed)
	nStrategies = 50
	T_sorted = sort(T_values)
	mu_sorted = sort(mu_values)

	histories = Dict{Tuple{Float64, Float64}, Vector{Vector{Float64}}}()
	trial_ps = Dict{Tuple{Float64, Float64}, Vector{Float64}}()
	final_p_grid = zeros(length(T_sorted), length(mu_sorted))
	sd_p_grid = zeros(length(T_sorted), length(mu_sorted))

	for (i, T_val) in enumerate(T_sorted), (j, mu_val) in enumerate(mu_sorted)
		Apd = [4.0 0.0; T_val 1.0]
		players = Players(Apd, nStrategies)
		avghistory = [zeros(2) for _ in 1:(nMutations + 1)]
		trial_end_ps = zeros(ntrials)

		for t in 1:ntrials
			set!(players, [0.075, 0.075], 0.025)
			avghistory[1] .+= avgstrategy(players)

			for mut in 1:nMutations
				mutate!(players, mu_val)
				simulate!(players, nGenerations; dt=dt)
				avghistory[mut + 1] .+= avgstrategy(players)
			end
			trial_end_ps[t] = avgstrategy(players)[1]
		end

		traj = avghistory ./ ntrials
		histories[(T_val, mu_val)] = traj
		trial_ps[(T_val, mu_val)] = copy(trial_end_ps)
		final_p_grid[i, j] = mean(trial_end_ps)
		sd_p_grid[i, j] = ntrials > 1 ? std(trial_end_ps) : 0.0
		println("Completed (T=$(T_val), mu=$(mu_val)) -> final mean p = $(round(final_p_grid[i, j]; digits=3)) ± $(round(sd_p_grid[i, j]; digits=3))")
	end

	t_spread = final_p_grid[end, :] .- final_p_grid[1, :]
	mu_spread = final_p_grid[:, end] .- final_p_grid[:, 1]
	interaction_diff = maximum(t_spread) - minimum(t_spread)

	println("\nFinal mean p matrix (rows = T, cols = mu):")
	display(round.(final_p_grid; digits=3))
	println("SD matrix (rows = T, cols = mu):")
	display(round.(sd_p_grid; digits=3))
	println("T spread (T_max - T_min) across mu: ", round.(t_spread; digits=3))
	println("mu spread (mu_max - mu_min) across T: ", round.(mu_spread; digits=3))
	println("Interaction range |Δp_T(mu_high) - Δp_T(mu_low)| = ", round(interaction_diff; digits=3))

	present(histories, T_sorted, mu_sorted, final_p_grid, sd_p_grid, trial_ps;
		ntrials=ntrials, nMutations=nMutations, nGenerations=nGenerations, dt=dt)
	return (histories=histories, final_p_grid=final_p_grid, sd_p_grid=sd_p_grid,
		trial_ps=trial_ps, T_values=T_sorted, mu_values=mu_sorted)
end

end # module Cooperation	