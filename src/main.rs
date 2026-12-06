#![cfg_attr(windows, windows_subsystem = "windows")]

slint::include_modules!();

#[cfg(feature = "demo")]
mod demo;
mod importer;

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use korimako::art;
use korimako::library::{Library, Playlist};
use korimako::lyrics::Lyrics;
use korimako::model::{Card, Collection, Kind, Shelf, Track, fmt_time};
use korimako::mpris::{Ctl, Meta, Mpris};
use korimako::net::{Hub, Net};
use automix::player::{AutoMixPlayer as Player, PlayerCmd as Cmd, PlayerEvt as Evt};
use korimako::viz::Viz;
use korimako::{proxy, warp};
use slint::{
    ComponentHandle, Image, Model, ModelRc, Rgba8Pixel, SharedPixelBuffer, SharedString, VecModel,
};
use tokio::sync::Notify;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_SOURCE: (u8, u8, u8) = (0x8e, 0xc5, 0xff);

struct Ctx {
    rt: tokio::runtime::Handle,
    hub: Arc<Hub>,
    lib: Arc<Library>,
    player: Player,
    proxy: SocketAddr,
    dir: PathBuf,
    imgs: Arc<ImgQ>,
    viz: Option<Viz>,
    dl: Arc<korimako::dl::Downloads>,
}

type Job =
    Box<dyn FnOnce() -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> + Send>;

#[derive(Default)]
struct ImgQ {
    jobs: std::sync::Mutex<Vec<(u128, Job)>>,
    notify: Notify,
}

impl ImgQ {
    fn push(&self, j: Job) {
        let batch = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() / 250)
            .unwrap_or(0);
        self.jobs.lock().unwrap().push((batch, j));
        self.notify.notify_one();
    }

    fn workers(self: &Arc<Self>, rt: &tokio::runtime::Runtime, n: usize) {
        for _ in 0..n {
            let q = self.clone();
            rt.spawn(async move {
                loop {
                    let j = {
                        let mut v = q.jobs.lock().unwrap();
                        let newest = v.iter().map(|x| x.0).max();
                        newest
                            .and_then(|b| v.iter().position(|x| x.0 == b))
                            .map(|i| v.remove(i).1)
                    };
                    match j {
                        Some(j) => j().await,
                        None => q.notify.notified().await,
                    }
                }
            });
        }
    }
}

static CTX: OnceLock<Ctx> = OnceLock::new();
static MPRIS: OnceLock<Mpris> = OnceLock::new();
static WARP_SOCKS: OnceLock<SocketAddr> = OnceLock::new();

fn ctx() -> &'static Ctx {
    CTX.get().unwrap()
}

#[derive(Clone)]
enum Nav {
    Page(i32),
    Detail(String, String),
}

#[derive(Clone)]
enum Target {
    Track(Track),
    Card(Card),
    Local(i64),
}

#[derive(Default)]
struct St {
    tracks: HashMap<String, Vec<Track>>,
    cards: HashMap<String, Vec<Card>>,
    playlists: Vec<Playlist>,
    liked: HashSet<String>,
    downloaded: HashSet<String>,
    auto_dl: bool,
    queue: Vec<Track>,
    original: Option<Vec<Track>>,
    pos: usize,
    shuffle: bool,
    repeat: i32,
    cur: Option<Track>,
    cur_pos: f64,
    cur_dur: f64,
    shown_pos: f64,
    playing: bool,
    loaded: bool,
    fails: u32,
    nav: Vec<Nav>,
    here: Option<Nav>,
    detail: Option<Collection>,
    detail_cache: HashMap<String, Collection>,
    detail_gen: u64,
    search_gen: u64,
    suggest_gen: u64,
    imgs: HashMap<String, Image>,
    pending: HashSet<String>,
    cover_url: String,
    detail_cover: String,
    lyrics_for: String,
    lyr: Option<Lyrics>,
    lyr_line: i32,
    lyr_word: i32,
    lyr_q: i32,
    pos_at: Option<Instant>,
    clock: f64,
    last_tick: Option<Instant>,
    bass: f32,
    glass: bool,
    radio_for: String,
    menu: Option<Target>,
    dialog_track: Option<Track>,
    home_loaded: bool,
    home_yt: Option<Vec<Shelf>>,
    foryou: Option<korimako::reco::ForYou>,
    fresh: Option<korimako::fresh::Fresh>,
    fresh_seen: HashSet<String>,
    fresh_busy: bool,
    foryou_busy: bool,
    genres_state: u8,
    toast_serial: u64,
    dynamic: bool,
    autoplay: bool,
    seed: u64,
    lfm_keys: Option<korimako::lastfm::Keys>,
    lfm: Option<korimako::lastfm::Session>,
    lfm_flushing: bool,
    play_ts: i64,
    listened: f64,
    last_p: f64,
    scrobbled: bool,
    discord: bool,
    discord_id: String,
    discord_tx: Option<tokio::sync::watch::Sender<korimako::discord::Want>>,
    blend: bool,
    classic_crossfade: bool,
    blending: bool,
    blend_prepped: bool,
    blend_frames: Vec<(Vec<u8>, u32)>,
    blend_images: Vec<Option<Image>>,
    blend_last_idx: Option<usize>,
    blend_last_color_p: f32,
    cur_scheme: Option<material_colors::scheme::Scheme>,
    next_scheme: Option<material_colors::scheme::Scheme>,
    queued_next: Option<(Track, String)>,
}

thread_local! {
    static FRAME: slint::Timer = slint::Timer::default();
    static BARS: Rc<VecModel<f32>> = Rc::new(VecModel::from(vec![0.0f32; korimako::viz::BARS]));
    static LYR: Rc<VecModel<LyricLine>> = Rc::new(VecModel::default());
    static ST: RefCell<St> = RefCell::new(St::default());
    static UI: RefCell<Option<slint::Weak<AppWindow>>> = const { RefCell::new(None) };
}

fn st<R>(f: impl FnOnce(&mut St) -> R) -> R {
    ST.with(|s| f(&mut s.borrow_mut()))
}

fn weak() -> slint::Weak<AppWindow> {
    UI.with(|u| u.borrow().clone().unwrap())
}

fn with_ui(f: impl FnOnce(&AppWindow)) {
    if let Some(ui) = weak().upgrade() {
        f(&ui);
    }
}

fn later(f: impl FnOnce(&AppWindow) + Send + 'static) {
    let w = ctx_weak();
    let _ = w.upgrade_in_event_loop(move |ui| f(&ui));
}

static WEAK: OnceLock<SendWeak> = OnceLock::new();

struct SendWeak(slint::Weak<AppWindow>);
unsafe impl Sync for SendWeak {}

fn ctx_weak() -> slint::Weak<AppWindow> {
    WEAK.get().unwrap().0.clone()
}

fn spawn<F>(f: F)
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    ctx().rt.spawn(f);
}

fn rand(n: usize) -> usize {
    st(|s| {
        if s.seed == 0 {
            s.seed = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(7)
                | 1;
        }
        s.seed ^= s.seed << 13;
        s.seed ^= s.seed >> 7;
        s.seed ^= s.seed << 17;
        (s.seed % n.max(1) as u64) as usize
    })
}

fn shuffle_vec<T>(v: &mut [T]) {
    for i in (1..v.len()).rev() {
        let j = rand(i + 1);
        v.swap(i, j);
    }
}

fn toast(msg: impl Into<String>) {
    let msg = msg.into();
    let serial = st(|s| {
        s.toast_serial += 1;
        s.toast_serial
    });
    with_ui(|ui| {
        let a = ui.global::<App>();
        a.set_toast(msg.into());
        a.set_toast_visible(true);
    });
    slint::Timer::single_shot(Duration::from_millis(4200), move || {
        if st(|s| s.toast_serial) == serial {
            with_ui(|ui| ui.global::<App>().set_toast_visible(false));
        }
    });
}

static UPDATING: AtomicBool = AtomicBool::new(false);

fn update_check(manual: bool) {
    let Some(k) = korimako::update::kind() else {
        return;
    };
    if UPDATING.swap(true, Ordering::SeqCst) {
        return;
    }
    later(move |ui| {
        let a = ui.global::<App>();
        a.set_update_busy(true);
        if manual {
            a.set_update_note("Checking for updates…".into());
        }
    });
    spawn(async move {
        let r: anyhow::Result<Option<String>> = async {
            let v = korimako::update::latest().await?;
            if !korimako::update::newer(&v, VERSION) {
                return Ok(None);
            }
            let note = format!("Downloading korimako {v}…");
            later(move |ui| ui.global::<App>().set_update_note(note.into()));
            korimako::update::install(&k, &v).await?;
            Ok(Some(v))
        }
        .await;
        later(move |ui| {
            let a = ui.global::<App>();
            a.set_update_busy(false);
            match r {
                Ok(Some(v)) => {
                    a.set_update_ready(true);
                    a.set_update_note(
                        format!("korimako {v} is ready. Restart to start using it.").into(),
                    );
                    toast(format!(
                        "korimako {v} is ready. Restart from Settings to update"
                    ));
                }
                Ok(None) => {
                    UPDATING.store(false, Ordering::SeqCst);
                    a.set_update_note(if manual {
                        "You're on the latest version".into()
                    } else {
                        "".into()
                    });
                }
                Err(e) => {
                    UPDATING.store(false, Ordering::SeqCst);
                    a.set_update_note(if manual {
                        format!("Couldn't check for updates ({e})").into()
                    } else {
                        "".into()
                    });
                }
            }
        });
    });
}

fn greeting() -> String {
    match korimako::reco::local_clock().0 {
        5..=11 => "Good morning",
        12..=17 => "Good afternoon",
        _ => "Good evening",
    }
    .into()
}

fn image(url: &str, size: u32, theme: bool) -> Image {
    if url.is_empty() {
        return Image::default();
    }
    let key = format!("{size}:{url}");
    if let Some(i) = st(|s| s.imgs.get(&key).cloned()) {
        if theme {
            request_theme(url, size);
        }
        return i;
    }
    if !st(|s| s.pending.insert(key.clone())) {
        return Image::default();
    }
    let url = url.to_string();
    ctx().imgs.push(Box::new(move || {
        Box::pin(async move {
            let http = ctx().hub.net().http.clone();
            let px = art::load(&http, &url, size).await;
            let scheme = if theme {
                px.as_ref().map(|p| art::scheme(art::source_color(p)))
            } else {
                None
            };
            later(move |ui| {
                st(|s| s.pending.remove(&key));
                let Some(px) = px else { return };
                let buf =
                    SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(&px.rgba, px.size, px.size);
                let img = Image::from_rgba8(buf);
                st(|s| {
                    if s.imgs.len() > 600 {
                        s.imgs.clear();
                    }
                    s.imgs.insert(key.clone(), img.clone());
                });
                apply_image(ui, &url, size, &img);
                if let Some(sc) = scheme
                    && st(|s| s.cover_url == url && s.dynamic)
                {
                    st(|s| s.cur_scheme = Some(sc.clone()));
                    set_scheme(ui, &sc);
                }
            });
        })
    }));
    Image::default()
}

fn request_theme(url: &str, size: u32) {
    if !st(|s| s.dynamic) {
        return;
    }
    let url = url.to_string();
    spawn(async move {
        let http = ctx().hub.net().http.clone();
        let Some(px) = art::load(&http, &url, size.min(128)).await else {
            return;
        };
        let sc = art::scheme(art::source_color(&px));
        later(move |ui| {
            if st(|s| s.cover_url == url && s.dynamic) {
                st(|s| s.cur_scheme = Some(sc.clone()));
                set_scheme(ui, &sc);
            }
        });
    });
}

fn col(c: material_colors::color::Rgb) -> slint::Color {
    slint::Color::from_rgb_u8(c.red, c.green, c.blue)
}

fn set_scheme(ui: &AppWindow, s: &material_colors::scheme::Scheme) {
    let t = ui.global::<Theme>();
    t.set_surface(col(s.surface));
    t.set_surface_dim(col(s.surface_dim));
    t.set_surface_container_lowest(col(s.surface_container_lowest));
    t.set_surface_container_low(col(s.surface_container_low));
    t.set_surface_container(col(s.surface_container));
    t.set_surface_container_high(col(s.surface_container_high));
    t.set_surface_container_highest(col(s.surface_container_highest));
    t.set_on_surface(col(s.on_surface));
    t.set_on_surface_variant(col(s.on_surface_variant));
    t.set_outline(col(s.outline));
    t.set_outline_variant(col(s.outline_variant));
    t.set_primary(col(s.primary));
    t.set_on_primary(col(s.on_primary));
    t.set_primary_container(col(s.primary_container));
    t.set_on_primary_container(col(s.on_primary_container));
    t.set_secondary(col(s.secondary));
    t.set_secondary_container(col(s.secondary_container));
    t.set_on_secondary_container(col(s.on_secondary_container));
    t.set_tertiary(col(s.tertiary));
    t.set_tertiary_container(col(s.tertiary_container));
    t.set_on_tertiary_container(col(s.on_tertiary_container));
    t.set_error(col(s.error));
    t.set_inverse_surface(col(s.inverse_surface));
    t.set_inverse_on_surface(col(s.inverse_on_surface));
}

fn lerp_rgb(a: material_colors::color::Rgb, b: material_colors::color::Rgb, t: f32) -> slint::Color {
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t) as u8;
    slint::Color::from_rgb_u8(f(a.red, b.red), f(a.green, b.green), f(a.blue, b.blue))
}

fn set_scheme_lerp(
    ui: &AppWindow,
    a: &material_colors::scheme::Scheme,
    b: &material_colors::scheme::Scheme,
    t: f32,
) {
    let t = t.clamp(0.0, 1.0);
    let th = ui.global::<Theme>();
    th.set_surface(lerp_rgb(a.surface, b.surface, t));
    th.set_surface_dim(lerp_rgb(a.surface_dim, b.surface_dim, t));
    th.set_surface_container_lowest(lerp_rgb(a.surface_container_lowest, b.surface_container_lowest, t));
    th.set_surface_container_low(lerp_rgb(a.surface_container_low, b.surface_container_low, t));
    th.set_surface_container(lerp_rgb(a.surface_container, b.surface_container, t));
    th.set_surface_container_high(lerp_rgb(a.surface_container_high, b.surface_container_high, t));
    th.set_surface_container_highest(lerp_rgb(a.surface_container_highest, b.surface_container_highest, t));
    th.set_on_surface(lerp_rgb(a.on_surface, b.on_surface, t));
    th.set_on_surface_variant(lerp_rgb(a.on_surface_variant, b.on_surface_variant, t));
    th.set_outline(lerp_rgb(a.outline, b.outline, t));
    th.set_outline_variant(lerp_rgb(a.outline_variant, b.outline_variant, t));
    th.set_primary(lerp_rgb(a.primary, b.primary, t));
    th.set_on_primary(lerp_rgb(a.on_primary, b.on_primary, t));
    th.set_primary_container(lerp_rgb(a.primary_container, b.primary_container, t));
    th.set_on_primary_container(lerp_rgb(a.on_primary_container, b.on_primary_container, t));
    th.set_secondary(lerp_rgb(a.secondary, b.secondary, t));
    th.set_secondary_container(lerp_rgb(a.secondary_container, b.secondary_container, t));
    th.set_on_secondary_container(lerp_rgb(a.on_secondary_container, b.on_secondary_container, t));
    th.set_tertiary(lerp_rgb(a.tertiary, b.tertiary, t));
    th.set_tertiary_container(lerp_rgb(a.tertiary_container, b.tertiary_container, t));
    th.set_on_tertiary_container(lerp_rgb(a.on_tertiary_container, b.on_tertiary_container, t));
    th.set_error(lerp_rgb(a.error, b.error, t));
    th.set_inverse_surface(lerp_rgb(a.inverse_surface, b.inverse_surface, t));
    th.set_inverse_on_surface(lerp_rgb(a.inverse_on_surface, b.inverse_on_surface, t));
}

fn default_scheme(ui: &AppWindow) {
    let (r, g, b) = DEFAULT_SOURCE;
    let mut s = art::scheme(material_colors::color::Rgb::new(r, g, b));
    s.surface = material_colors::color::Rgb::new(0x13, 0x13, 0x13);
    s.primary = material_colors::color::Rgb::new(r, g, b);
    st(|st| st.cur_scheme = Some(s.clone()));
    set_scheme(ui, &s);
}

fn patch_tracks(m: ModelRc<TrackData>, url: &str, img: &Image) {
    for i in 0..m.row_count() {
        if let Some(mut r) = m.row_data(i)
            && r.cover_url == url
        {
            r.cover = img.clone();
            m.set_row_data(i, r);
        }
    }
}

fn patch_cards(m: ModelRc<CardData>, url: &str, img: &Image) {
    for i in 0..m.row_count() {
        if let Some(mut r) = m.row_data(i)
            && r.cover_url == url
        {
            r.cover = img.clone();
            m.set_row_data(i, r);
        }
    }
}

fn patch_shelves(m: ModelRc<ShelfData>, url: &str, img: &Image) {
    for i in 0..m.row_count() {
        if let Some(r) = m.row_data(i) {
            patch_cards(r.cards, url, img);
        }
    }
}

const ROW: u32 = 128;
const TILE: u32 = 360;
const BIG: u32 = 720;

fn apply_image(ui: &AppWindow, url: &str, size: u32, img: &Image) {
    let a = ui.global::<App>();
    match size {
        ROW => {
            patch_tracks(a.get_search_tracks(), url, img);
            patch_tracks(a.get_detail_tracks(), url, img);
            patch_tracks(a.get_liked(), url, img);
            patch_tracks(a.get_history(), url, img);
            patch_tracks(a.get_local(), url, img);
            patch_tracks(a.get_queue(), url, img);
        }
        TILE => {
            patch_shelves(a.get_home_shelves(), url, img);
            patch_shelves(a.get_detail_shelves(), url, img);
            patch_cards(a.get_search_top(), url, img);
            patch_cards(a.get_search_albums(), url, img);
            patch_cards(a.get_search_artists(), url, img);
            patch_cards(a.get_search_playlists(), url, img);
            patch_cards(a.get_saved(), url, img);
            let p = a.get_playlists();
            for i in 0..p.row_count() {
                if let Some(mut r) = p.row_data(i)
                    && r.cover_url == url
                {
                    r.cover = img.clone();
                    p.set_row_data(i, r);
                }
            }
        }
        _ => {
            if st(|s| s.cover_url == url) {
                a.set_cur_cover(img.clone());
            }
            if st(|s| s.detail_cover == url) {
                a.set_detail_cover(img.clone());
            }
        }
    }
}

fn track_data(t: &Track, liked: &HashSet<String>, downloaded: &HashSet<String>) -> TrackData {
    TrackData {
        downloaded: downloaded.contains(&t.id),
        dl: ctx().dl.is_pending(&t.id).unwrap_or(-1.0),
        id: t.id.clone().into(),
        title: t.title.clone().into(),
        artist: t.artist_line().into(),
        album: t
            .album
            .as_ref()
            .map(|a| a.1.clone())
            .unwrap_or_default()
            .into(),
        duration: if t.duration > 0 {
            fmt_time(t.duration).into()
        } else {
            SharedString::new()
        },
        cover: image(&t.cover, ROW, false),
        cover_url: t.cover.clone().into(),
        liked: liked.contains(&t.id),
        local: t.is_local(),
    }
}

fn tracks_model(v: &[Track]) -> ModelRc<TrackData> {
    let (liked, downloaded) = st(|s| (s.liked.clone(), s.downloaded.clone()));
    ModelRc::new(VecModel::from(
        v.iter()
            .map(|t| track_data(t, &liked, &downloaded))
            .collect::<Vec<_>>(),
    ))
}

fn card_data(c: &Card) -> CardData {
    let mix =
        c.id.strip_prefix("mix:")
            .and_then(|n| n.parse::<usize>().ok());
    CardData {
        kind: if mix.is_some() {
            "mix".into()
        } else {
            c.kind.as_str().into()
        },
        badge: mix.map(|n| (n + 1).to_string()).unwrap_or_default().into(),
        id: c.id.clone().into(),
        title: c.title.clone().into(),
        subtitle: c.subtitle.clone().into(),
        cover: image(&c.cover, TILE, false),
        cover_url: c.cover.clone().into(),
    }
}

fn cards_model(v: &[Card]) -> ModelRc<CardData> {
    ModelRc::new(VecModel::from(v.iter().map(card_data).collect::<Vec<_>>()))
}

fn track_card(t: &Track) -> Card {
    Card {
        kind: Kind::Track,
        id: t.id.clone(),
        title: t.title.clone(),
        subtitle: t.artist_line(),
        cover: t.cover.clone(),
    }
}

fn shelves_model(prefix: &str, shelves: &[Shelf]) -> ModelRc<ShelfData> {
    let mut out = Vec::new();
    for (i, s) in shelves.iter().enumerate() {
        let key = format!("{prefix}:{i}");
        let cards: Vec<Card> = if s.cards.is_empty() {
            s.tracks.iter().map(track_card).collect()
        } else {
            s.cards.clone()
        };
        let m = cards_model(&cards);
        st(|st| {
            st.cards.insert(key.clone(), cards);
            st.tracks.insert(key, s.tracks.clone());
        });
        out.push(ShelfData {
            title: s.title.clone().into(),
            cards: m,
        });
    }
    ModelRc::new(VecModel::from(out))
}

fn track_models(a: &App) -> [ModelRc<TrackData>; 7] {
    [
        a.get_search_tracks(),
        a.get_detail_tracks(),
        a.get_liked(),
        a.get_history(),
        a.get_local(),
        a.get_queue(),
        a.get_downloads(),
    ]
}

fn refresh_liked_flags(ui: &AppWindow) {
    let (liked, downloaded) = st(|s| (s.liked.clone(), s.downloaded.clone()));
    let a = ui.global::<App>();
    let dl = &ctx().dl;
    for m in track_models(&a) {
        for i in 0..m.row_count() {
            if let Some(mut r) = m.row_data(i) {
                let l = liked.contains(r.id.as_str());
                let d = downloaded.contains(r.id.as_str());
                let p = dl.is_pending(r.id.as_str()).unwrap_or(-1.0);
                if r.liked != l || r.downloaded != d || (r.dl - p).abs() > 0.001 {
                    r.liked = l;
                    r.downloaded = d;
                    r.dl = p;
                    m.set_row_data(i, r);
                }
            }
        }
    }
    let cur = st(|s| {
        s.cur
            .as_ref()
            .map(|t| (liked.contains(&t.id), downloaded.contains(&t.id)))
    });
    a.set_cur_liked(cur.map(|c| c.0).unwrap_or(false));
    a.set_cur_downloaded(cur.map(|c| c.1).unwrap_or(false));
    a.set_cur_dl(st(|s| s.cur.as_ref().and_then(|t| dl.is_pending(&t.id))).unwrap_or(-1.0));
    dl_status(ui);
}

fn dl_progress(ui: &AppWindow, id: &str, p: f32) {
    let a = ui.global::<App>();
    for m in track_models(&a) {
        for i in 0..m.row_count() {
            if let Some(mut r) = m.row_data(i)
                && r.id.as_str() == id
            {
                r.dl = p;
                m.set_row_data(i, r);
            }
        }
    }
    if a.get_cur_id().as_str() == id {
        a.set_cur_dl(p);
    }
    dl_status(ui);
}

fn fmt_bytes(n: u64) -> String {
    match n {
        0..=1023 => format!("{n} B"),
        1024..=1_048_575 => format!("{:.0} KB", n as f64 / 1024.0),
        1_048_576..=1_073_741_823 => format!("{:.0} MB", n as f64 / 1_048_576.0),
        _ => format!("{:.1} GB", n as f64 / 1_073_741_824.0),
    }
}

fn dl_status(ui: &AppWindow) {
    let a = ui.global::<App>();
    let s = ctx().dl.status();
    a.set_dl_pending(s.pending as i32);
    a.set_dl_progress(s.progress);
    let n = st(|s| s.downloaded.len());
    a.set_dl_summary(
        format!(
            "{n} {} · {}",
            if n == 1 { "song" } else { "songs" },
            fmt_bytes(ctx().lib.download_bytes())
        )
        .into(),
    );
}

fn download(ui: &AppWindow, v: Vec<Track>) {
    let total = v.iter().filter(|t| !t.is_local()).count();
    let n = ctx().dl.enqueue(v);
    if n == 0 {
        toast(if total == 0 {
            "Nothing to download"
        } else {
            "Already downloaded"
        });
    } else {
        toast(if n == 1 {
            "Downloading 1 song".to_string()
        } else {
            format!("Downloading {n} songs")
        });
    }
    refresh_liked_flags(ui);
}

fn undownload(ui: &AppWindow, ids: &[String]) {
    for id in ids {
        ctx().dl.remove(id);
    }
    st(|s| {
        ids.iter().for_each(|id| {
            s.downloaded.remove(id);
        })
    });
    refresh_liked_flags(ui);
    if ui.global::<App>().get_page() == 2 && ui.global::<App>().get_lib_tab() == 5 {
        refresh_library(ui);
    }
}

fn on_dl(e: korimako::dl::Ev) {
    use korimako::dl::Ev;
    later(move |ui| match e {
        Ev::Progress(id, p) => dl_progress(ui, &id, p),
        Ev::Done(t) => {
            st(|s| s.downloaded.insert(t.id.clone()));
            refresh_liked_flags(ui);
            let a = ui.global::<App>();
            if a.get_page() == 2 && a.get_lib_tab() == 5 {
                refresh_library(ui);
            }
        }
        Ev::Failed(t, e) => {
            toast(format!(
                "Couldn't download “{}”: {}",
                t.title,
                e.lines().next().unwrap_or("")
            ));
            refresh_liked_flags(ui);
        }
        Ev::Idle => {
            dl_status(ui);
        }
    });
}

fn set_page(ui: &AppWindow, page: i32) {
    let a = ui.global::<App>();
    a.set_page(page);
    a.set_can_back(st(|s| !s.nav.is_empty()));
    a.set_menu_open(false);
    if page == 2 {
        refresh_library(ui);
    }
    if page == 1 {
        load_genres();
    }
}

fn load_genres() {
    if st(|s| s.genres_state) != 0 {
        return;
    }
    st(|s| s.genres_state = 1);
    spawn(async move {
        let r = ctx().hub.net().yt.genres().await;
        later(move |ui| {
            let Ok(g) = r else {
                st(|s| s.genres_state = 0);
                return;
            };
            st(|s| s.genres_state = 2);
            let data = |mood: bool| -> ModelRc<GenreData> {
                let v: Vec<GenreData> = g
                    .iter()
                    .filter(|x| x.mood == mood)
                    .map(|x| GenreData {
                        id: x.id.clone().into(),
                        name: x.name.clone().into(),
                        color: genre_color(x.color),
                        face: Image::default(),
                    })
                    .collect();
                ModelRc::new(VecModel::from(v))
            };
            let a = ui.global::<App>();
            a.set_moods(data(true));
            a.set_genres(data(false));
            load_faces(g.iter().map(|x| x.id.clone()).collect());
        });
    });
}

fn load_faces(ids: Vec<String>) {
    use futures_util::StreamExt;
    spawn(async move {
        let lib = ctx().lib.clone();
        let net = ctx().hub.net();
        let mut known: HashMap<String, (String, String)> = lib
            .setting("genre_faces")
            .and_then(|v| serde_json::from_str(&v).ok())
            .unwrap_or_default();
        let show = |id: String, url: String| {
            let http = net.http.clone();
            async move {
                let Some(mut px) = art::load(&http, &url, 128).await else {
                    return;
                };
                let Ok(px) = tokio::task::spawn_blocking(move || {
                    korimako::faces::mask(&mut px);
                    px
                })
                .await
                else {
                    return;
                };
                later(move |ui| {
                    let buf = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(
                        &px.rgba, px.size, px.size,
                    );
                    let img = Image::from_rgba8_premultiplied(buf);
                    let a = ui.global::<App>();
                    for m in [a.get_moods(), a.get_genres()] {
                        for i in 0..m.row_count() {
                            if let Some(mut r) = m.row_data(i)
                                && r.id == id.as_str()
                            {
                                r.face = img.clone();
                                m.set_row_data(i, r);
                            }
                        }
                    }
                });
            }
        };
        let cached: Vec<(String, String)> = ids
            .iter()
            .filter_map(|id| known.get(id).map(|(_, u)| (id.clone(), u.clone())))
            .collect();
        futures_util::stream::iter(cached)
            .for_each_concurrent(6, |(id, u)| show(id, u))
            .await;
        let missing: Vec<String> = ids
            .into_iter()
            .filter(|id| !known.contains_key(id))
            .collect();
        if missing.is_empty() {
            return;
        }
        let lists: Vec<(String, Vec<(String, String)>)> = futures_util::stream::iter(missing)
            .map(|id| {
                let net = net.clone();
                async move {
                    let l = net.yt.genre_artists(&id).await.unwrap_or_default();
                    (id, l)
                }
            })
            .buffered(6)
            .collect()
            .await;
        let mut used: HashSet<String> = known.values().map(|(a, _)| a.clone()).collect();
        let mut picks = Vec::new();
        for (id, l) in lists {
            if let Some((aid, name)) = l
                .iter()
                .find(|(a, _)| !used.contains(a))
                .or(l.first())
                .cloned()
            {
                used.insert(aid.clone());
                picks.push((id, aid, name));
            }
        }
        let found: Vec<(String, String, Option<String>)> = futures_util::stream::iter(picks)
            .map(|(id, aid, name)| {
                let net = net.clone();
                async move {
                    let u = net.yt.artist_avatar(&aid, &name).await.ok().flatten();
                    (id, aid, u)
                }
            })
            .buffered(6)
            .collect()
            .await;
        let mut fresh = Vec::new();
        for (id, aid, u) in found {
            if let Some(u) = u {
                known.insert(id.clone(), (aid, u.clone()));
                fresh.push((id, u));
            }
        }
        lib.set_setting(
            "genre_faces",
            &serde_json::to_string(&known).unwrap_or_default(),
        );
        futures_util::stream::iter(fresh)
            .for_each_concurrent(6, |(id, u)| show(id, u))
            .await;
    });
}

fn genre_color(c: u32) -> slint::Color {
    let c = if c == 0 { 0x8ab4f8 } else { c };
    slint::Color::from_rgb_u8(
        ((c >> 16) & 0xff) as u8,
        ((c >> 8) & 0xff) as u8,
        (c & 0xff) as u8,
    )
}

fn navigate(ui: &AppWindow, page: i32) {
    st(|s| {
        s.nav.clear();
        s.here = Some(Nav::Page(page));
    });
    ui.global::<App>().set_np_open(false);
    set_page(ui, page);
}

fn push_here() {
    st(|s| {
        if let Some(h) = s.here.clone() {
            s.nav.push(h);
        }
    });
}

fn back(ui: &AppWindow) {
    let Some(n) = st(|s| s.nav.pop()) else { return };
    match n {
        Nav::Page(p) => {
            st(|s| s.here = Some(Nav::Page(p)));
            set_page(ui, p);
        }
        Nav::Detail(k, id) => open_detail(ui, &k, &id, false),
    }
}

fn open_detail(ui: &AppWindow, kind: &str, id: &str, push: bool) {
    if push {
        push_here();
    }
    st(|s| s.here = Some(Nav::Detail(kind.to_string(), id.to_string())));
    let a = ui.global::<App>();
    a.set_np_open(false);
    a.set_detail_kind(kind.into());
    a.set_detail_id(id.into());
    a.set_detail_error("".into());
    set_page(ui, 4);
    if kind == "local-playlist" {
        let pid: i64 = id.parse().unwrap_or(0);
        let lib = &ctx().lib;
        let tracks = lib.playlist_tracks(pid);
        let n = tracks.len();
        let c = Collection {
            kind: None,
            id: id.into(),
            title: lib.playlist_name(pid).unwrap_or_else(|| "Playlist".into()),
            subtitle: format!(
                "Your playlist · {n} {}",
                if n == 1 { "song" } else { "songs" }
            ),
            description: String::new(),
            cover: tracks
                .first()
                .map(|t| art::hires(&t.cover, BIG))
                .unwrap_or_default(),
            tracks,
            shelves: vec![],
            more: None,
        };
        fill_detail(ui, c);
        return;
    }
    if kind == "mix" {
        let Some(m) = daily_mix(id) else { return };
        let n = m.tracks.len();
        let c = Collection {
            kind: None,
            id: id.into(),
            title: m.title,
            subtitle: format!("{} · {n} songs · Made for you today", m.subtitle),
            description: String::new(),
            cover: art::hires(&m.cover, BIG),
            tracks: m.tracks,
            shelves: vec![],
            more: None,
        };
        fill_detail(ui, c);
        return;
    }
    if kind == "album" && mark_fresh_seen(id) {
        render_home(ui);
    }
    let key = format!("{kind}:{id}");
    if let Some(c) = st(|s| s.detail_cache.get(&key).cloned()) {
        fill_detail(ui, c);
        return;
    }
    a.set_detail_loading(true);
    a.set_detail_tracks(ModelRc::default());
    a.set_detail_shelves(ModelRc::default());
    a.set_detail_title("".into());
    let generation = st(|s| {
        s.detail_gen += 1;
        s.detail_gen
    });
    let (kind, id) = (kind.to_string(), id.to_string());
    spawn(async move {
        let net = ctx().hub.net();
        let r = match kind.as_str() {
            "album" => net.yt.album(&id).await,
            "artist" => net.yt.artist(&id).await,
            "genre" => net.yt.genre(&id).await,
            "charts" => net.yt.charts(&id).await,
            _ => net.yt.playlist(&id).await,
        };
        later(move |ui| {
            if st(|s| s.detail_gen) != generation {
                return;
            }
            let a = ui.global::<App>();
            a.set_detail_loading(false);
            match r {
                Ok(c) => {
                    st(|s| s.detail_cache.insert(key, c.clone()));
                    fill_detail(ui, c);
                }
                Err(e) => a.set_detail_error(short_err(&e).into()),
            }
        });
    });
}

fn short_err(e: &anyhow::Error) -> String {
    let s = e.to_string();
    let s = s.lines().next().unwrap_or("").to_string();
    if s.len() > 140 {
        format!(
            "{}…",
            &s[..s.char_indices().nth(140).map(|x| x.0).unwrap_or(s.len())]
        )
    } else {
        s
    }
}

fn fill_detail(ui: &AppWindow, c: Collection) {
    let a = ui.global::<App>();
    a.set_detail_loading(false);
    a.set_detail_title(c.title.clone().into());
    a.set_detail_subtitle(c.subtitle.clone().into());
    let mut desc: String = c
        .description
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if desc.chars().count() > 320 {
        let cut: String = desc.chars().take(320).collect();
        desc = format!("{}…", cut.rsplit_once(' ').map(|x| x.0).unwrap_or(&cut));
    }
    a.set_detail_description(desc.into());
    a.set_detail_more(c.more.clone().unwrap_or_default().into());
    let cover = if c.cover.is_empty() {
        c.tracks
            .first()
            .map(|t| art::hires(&t.cover, BIG))
            .unwrap_or_default()
    } else {
        c.cover.clone()
    };
    st(|s| s.detail_cover = cover.clone());
    a.set_detail_cover(image(&cover, BIG, false));
    a.set_detail_tracks(tracks_model(&c.tracks));
    a.set_detail_shelves(shelves_model("detail", &c.shelves));
    if let Some(k) = c.kind {
        a.set_detail_saved(ctx().lib.is_saved(k, &c.id));
    }
    st(|s| {
        s.tracks.insert("detail".into(), c.tracks.clone());
        s.detail = Some(c);
    });
    detail_dl_flag(ui);
}

fn detail_dl_flag(ui: &AppWindow) {
    let v = st(|s| s.tracks.get("detail").cloned().unwrap_or_default());
    let all = !v.is_empty()
        && st(|s| {
            v.iter()
                .all(|t| s.downloaded.contains(&t.id) || t.is_local())
        });
    ui.global::<App>().set_detail_downloaded(all);
}

fn detail_card() -> Option<Card> {
    st(|s| {
        let c = s.detail.as_ref()?;
        Some(Card {
            kind: c.kind?,
            id: c.id.clone(),
            title: c.title.clone(),
            subtitle: c.subtitle.clone(),
            cover: c.cover.clone(),
        })
    })
}

fn refresh_playlists(ui: &AppWindow) {
    let pls = ctx().lib.playlists();
    let m: Vec<PlaylistData> = pls
        .iter()
        .map(|p| PlaylistData {
            id: p.id as i32,
            name: p.name.clone().into(),
            count: format!(
                "{} {}",
                p.count,
                if p.count == 1 { "song" } else { "songs" }
            )
            .into(),
            cover: image(&p.cover, TILE, false),
            cover_url: p.cover.clone().into(),
        })
        .collect();
    ui.global::<App>()
        .set_playlists(ModelRc::new(VecModel::from(m)));
    st(|s| s.playlists = pls);
}

fn refresh_library(ui: &AppWindow) {
    let a = ui.global::<App>();
    let lib = &ctx().lib;
    match a.get_lib_tab() {
        0 => {
            let v = lib.liked();
            a.set_liked(tracks_model(&v));
            st(|s| s.tracks.insert("liked".into(), v));
        }
        1 => refresh_playlists(ui),
        2 => {
            let v = lib.saved();
            a.set_saved(cards_model(&v));
            st(|s| s.cards.insert("saved".into(), v));
        }
        3 => {
            let v = lib.history(300);
            a.set_history(tracks_model(&v));
            st(|s| s.tracks.insert("history".into(), v));
        }
        5 => {
            let v = lib.downloads();
            a.set_downloads(tracks_model(&v));
            st(|s| s.tracks.insert("downloads".into(), v));
            dl_status(ui);
        }
        _ => {
            let v = lib.local_tracks();
            a.set_local(tracks_model(&v));
            st(|s| s.tracks.insert("local".into(), v));
        }
    }
}

fn refresh_queue(ui: &AppWindow) {
    let (q, pos) = st(|s| (s.queue.clone(), s.pos));
    let a = ui.global::<App>();
    a.set_queue(tracks_model(&q));
    a.set_queue_index(pos as i32);
    st(|s| s.tracks.insert("queue".into(), q));
}

fn play_list(ui: &AppWindow, mut tracks: Vec<Track>, index: usize, force_shuffle: bool) {
    if tracks.is_empty() {
        return;
    }
    let index = index.min(tracks.len() - 1);
    let shuffle = force_shuffle || st(|s| s.shuffle);
    let pos = if shuffle {
        let orig = tracks.clone();
        let first = if force_shuffle {
            rand(tracks.len())
        } else {
            index
        };
        let chosen = tracks.remove(first);
        shuffle_vec(&mut tracks);
        tracks.insert(0, chosen);
        st(|s| {
            s.original = Some(orig);
            s.shuffle = true;
        });
        ui.global::<App>().set_shuffle(true);
        0
    } else {
        st(|s| s.original = None);
        index
    };
    st(|s| {
        s.queue = tracks;
        s.pos = pos;
        s.fails = 0;
        s.radio_for.clear();
    });
    start(ui);
    refresh_queue(ui);
}

fn stream_url(t: &Track) -> String {
    match &t.path {
        Some(p) => p.clone(),
        None => ctx()
            .lib
            .download_path(&t.id)
            .unwrap_or_else(|| format!("http://{}/yt/{}", ctx().proxy, t.id)),
    }
}

fn is_offline_ready(t: &Track) -> bool {
    t.is_local() || st(|s| s.downloaded.contains(&t.id))
}

fn start(ui: &AppWindow) {
    let Some(t) = st(|s| s.queue.get(s.pos).cloned()) else {
        return;
    };
    begin_track(ui, t);
}

fn begin_track(ui: &AppWindow, t: Track) {
    let a = ui.global::<App>();
    let cover = if t.is_local() {
        t.cover.clone()
    } else {
        art::hires(&t.cover, BIG)
    };
    st(|s| {
        s.cur = Some(t.clone());
        s.cur_pos = 0.0;
        s.cur_dur = t.duration as f64;
        s.shown_pos = 0.0;
        s.playing = true;
        s.loaded = false;
        s.cover_url = cover.clone();
        s.play_ts = unix();
        s.listened = 0.0;
        s.last_p = 0.0;
        s.scrobbled = false;
        s.blend_prepped = false;
        s.blend_frames.clear();
        s.blend_images.clear();
        s.blend_last_idx = None;
        s.blend_last_color_p = -1.0;
        s.next_scheme = None;
        s.queued_next = None;
        s.blending = false;
    });
    a.set_has_track(true);
    a.set_cur_id(t.id.clone().into());
    a.set_cur_title(t.title.clone().into());
    a.set_cur_artist(t.artist_line().into());
    a.set_cur_album(
        t.album
            .as_ref()
            .map(|x| x.1.clone())
            .unwrap_or_default()
            .into(),
    );
    a.set_cur_local(t.is_local());
    a.set_cur_liked(st(|s| s.liked.contains(&t.id)));
    a.set_cur_downloaded(st(|s| s.downloaded.contains(&t.id)));
    a.set_cur_dl(ctx().dl.is_pending(&t.id).unwrap_or(-1.0));
    a.set_cur_cover(image(&cover, BIG, true));
    a.set_playing(true);
    a.set_buffering(true);
    a.set_position(0.0);
    a.set_duration(t.duration as f32);
    a.set_pos_text("0:00".into());
    a.set_dur_text(if t.duration > 0 {
        fmt_time(t.duration).into()
    } else {
        "".into()
    });
    a.set_queue_index(st(|s| s.pos) as i32);
    clear_lyrics(ui);
    if a.get_np_open() && a.get_np_tab() == 1 {
        load_lyrics(ui);
    }
    load_backdrop(&cover);
    frame_sync(ui);
    a.set_blending(false);
    a.set_blend_frame(Image::default());
    a.set_blend_to_backdrop(Image::default());
    a.set_transition_kind("".into());
    ctx().player.send(Cmd::Load {
        id: t.id.clone(),
        source: stream_url(&t),
        start_secs: 0.0,
    });
    if !t.is_local() {
        ctx().lib.put(&t);
    }
    ctx().lib.add_history(&t);
    mpris_update();
    lfm_now_playing();
    prefetch_next();
    maybe_autoplay(ui);
}

fn prefetch_next() {
    let next = st(|s| s.queue.get(s.pos + 1).cloned());
    if let Some(n) = next
        && !is_offline_ready(&n)
    {
        spawn(async move {
            tokio::time::sleep(Duration::from_secs(3)).await;
            let _ = ctx().hub.stream(&n.id).await;
        });
    }
}

fn maybe_autoplay(_ui: &AppWindow) {
    let (go, seed, queue) = st(|s| {
        let remaining = s.queue.len().saturating_sub(s.pos + 1);
        let Some(cur) = s.cur.clone() else {
            return (false, None, vec![]);
        };
        if !s.autoplay || remaining > 1 || s.repeat == 1 || s.radio_for == cur.id {
            return (false, None, vec![]);
        }
        s.radio_for = cur.id.clone();
        (true, Some(cur), s.queue.clone())
    });
    if !go {
        return;
    }
    let seed = seed.unwrap();
    spawn(async move {
        let r = if !seed.is_local() && online() {
            ctx().hub.net().yt.radio(&seed.id).await.ok()
        } else {
            None
        };
        let lib = ctx().lib.clone();
        let p = korimako::reco::Profile::build(&lib);
        let mut list = r
            .map(|v| korimako::reco::rank_autoplay(&p, &queue, v))
            .unwrap_or_default();
        if list.is_empty() {
            let mut pool = lib.downloads();
            pool.extend(lib.local_tracks());
            list = korimako::reco::offline_autoplay(&p, &seed, &queue, pool);
        }
        later(move |ui| {
            if list.is_empty() {
                return;
            }
            st(|s| {
                let have: HashSet<String> = s.queue.iter().map(|t| t.id.clone()).collect();
                for t in list {
                    if !have.contains(&t.id) {
                        s.queue.push(t);
                    }
                }
            });
            refresh_queue(ui);
            prefetch_next();
            mpris_update();
        });
    });
}

fn advance(ui: &AppWindow, auto: bool) {
    if !auto {
        let a = ui.global::<App>();
        let (pos, dur) = (a.get_position(), a.get_duration());
        if let Some(cur) = st(|s| s.cur.clone())
            && pos > 1.0
            && pos < 30.0f32.min(dur * 0.5)
        {
            ctx().lib.add_skip(&cur.id);
        }
    }
    let action = st(|s| {
        if auto && s.repeat == 2 {
            return 1;
        }
        if s.pos + 1 < s.queue.len() {
            s.pos += 1;
            return 1;
        }
        if s.repeat == 1 && !s.queue.is_empty() {
            s.pos = 0;
            return 1;
        }
        0
    });
    if action == 1 {
        start(ui);
        ui.global::<App>().set_queue_index(st(|s| s.pos) as i32);
    } else if auto {
        st(|s| s.playing = false);
        let a = ui.global::<App>();
        a.set_playing(false);
        a.set_buffering(false);
        mpris_update();
    }
}

fn prev(ui: &AppWindow) {
    let restart = st(|s| s.cur_pos > 4.0 || s.pos == 0);
    if restart {
        ctx().player.send(Cmd::Seek(0.0));
        return;
    }
    st(|s| s.pos -= 1);
    start(ui);
}

/// Pre-render cookie9 blend frames, next-track color scheme, and blurred backdrop off the UI thread.
fn prep_blend_assets(
    cur_px: Option<SharedPixelBuffer<Rgba8Pixel>>,
    next_px: Option<SharedPixelBuffer<Rgba8Pixel>>,
    cover_url: String,
) {
    spawn(async move {
        let (nb, nw, nh) = if let Some(n) = next_px {
            (n.as_bytes().to_vec(), n.width(), n.height())
        } else if let Some(px) = art::load(&ctx().hub.net().http, &cover_url, BIG).await {
            (px.rgba, px.size, px.size)
        } else {
            return;
        };
        let nb_copy = nb.clone();
        let (frames, next_sc, bd) = tokio::task::spawn_blocking(move || {
            let frames = if let Some(c) = cur_px {
                art::prerender_cookie9_frames(
                    c.as_bytes(),
                    c.width(),
                    c.height(),
                    &nb,
                    nw,
                    nh,
                    300,
                )
            } else {
                vec![]
            };
            let sc = art::scheme(art::source_color_wh(&nb_copy, nw, nh));
            let bd = art::backdrop_wh(&nb_copy, nw, nh);
            (frames, sc, bd)
        })
        .await
        .unwrap_or_else(|_| {
            (
                vec![],
                art::scheme(material_colors::color::Rgb::new(0x8e, 0xc5, 0xff)),
                art::Pixels {
                    rgba: vec![0; 4],
                    size: 1,
                },
            )
        });
        later(move |ui| {
            let n = frames.len();
            let bd_img = Image::from_rgba8(
                SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(&bd.rgba, bd.size, bd.size),
            );
            ui.global::<App>().set_blend_to_backdrop(bd_img);
            st(|s| {
                s.blend_frames = frames;
                s.blend_images = vec![None; n];
                s.blend_last_idx = None;
                s.next_scheme = Some(next_sc);
            });
        });
    });
}

fn on_evt(ui: &AppWindow, e: Evt) {
    let a = ui.global::<App>();
    match e {
        Evt::Pos(p) => {
            lfm_progress(p);
            automix_progress();
            // pre-convert up to 20 pre-rendered blend frames per tick before transition starts
            st(|s| {
                if !s.blending && !s.blend_frames.is_empty() {
                    for _ in 0..20 {
                        if let Some(idx) = s.blend_images.iter().position(|x| x.is_none()) {
                            let (ref mut buf, sz) = s.blend_frames[idx];
                            if !buf.is_empty() {
                                s.blend_images[idx] = Some(Image::from_rgba8(
                                    SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(buf, sz, sz),
                                ));
                                *buf = Vec::new();
                            }
                        } else {
                            break;
                        }
                    }
                }
            });
            let (show, dur) = st(|s| {
                s.cur_pos = p;
                s.pos_at = Some(Instant::now());
                let show = (p - s.shown_pos).abs() >= 0.25;
                if show {
                    s.shown_pos = p;
                }
                (show, s.cur_dur)
            });
            if show {
                a.set_position(p as f32);
                a.set_pos_text(fmt_time(p as u32).into());
                if dur > 0.0 {
                    a.set_duration(dur as f32);
                }
                let us = (p * 1e6) as i64;
                spawn(async move {
                    if let Some(m) = MPRIS.get() {
                        m.position(us, false).await;
                    }
                });
            }
        }
        Evt::Duration(d) => {
            if d > 0.0 {
                st(|s| s.cur_dur = d);
                a.set_duration(d as f32);
                a.set_dur_text(fmt_time(d as u32).into());
                presence_update();
            }
        }
        Evt::Paused(p) => {
            st(|s| {
                s.playing = !p;
                s.pos_at = None;
            });
            a.set_playing(!p);
            mpris_update();
            frame_sync(ui);
        }
        Evt::Buffering(b) => a.set_buffering(b),
        Evt::Loaded => {
            st(|s| {
                s.fails = 0;
                s.loaded = true;
            });
            a.set_buffering(false);
            presence_update();
        }
        Evt::TransitionPlanned(p) => {
            let kind_str = format!("{:?}", p.kind);
            a.set_transition_kind(kind_str.into());
            if let Some(cur) = st(|s| s.cur.clone()) {
                a.set_blend_from(cur.title.into());
            }
            if let Some((nt, _)) = st(|s| s.queued_next.clone()) {
                a.set_blend_to(nt.title.clone().into());
                let cover = if nt.is_local() {
                    nt.cover.clone()
                } else {
                    art::hires(&nt.cover, BIG)
                };
                let next_img = image(&cover, BIG, true);
                a.set_blend_to_cover(next_img.clone());
                let cur_px = a.get_cur_cover().to_rgba8();
                let next_px = next_img.to_rgba8();
                prep_blend_assets(cur_px, next_px, cover);
            }
        }
        Evt::TransitionStart { kind, .. } => {
            st(|s| {
                s.blending = true;
                s.blend_last_idx = None;
                s.blend_last_color_p = -1.0;
            });
            a.set_blending(true);
            a.set_transition_kind(format!("{kind:?}").into());
            if let Some((nt, _)) = st(|s| s.queued_next.clone()) {
                let cover = if nt.is_local() {
                    nt.cover.clone()
                } else {
                    art::hires(&nt.cover, BIG)
                };
                let next_img = image(&cover, BIG, true);
                a.set_blend_to_cover(next_img.clone());
                if st(|s| s.blend_frames.is_empty() || s.next_scheme.is_none()) {
                    let cur_px = a.get_cur_cover().to_rgba8();
                    let next_px = next_img.to_rgba8();
                    prep_blend_assets(cur_px, next_px, cover);
                }
            }
        }
        Evt::TransitionProgress(prog) => {
            st(|s| s.blending = true);
            a.set_blending(true);
            a.set_transition_progress(prog);
            let (img, schemes) = st(|s| {
                let schemes = if (prog - s.blend_last_color_p).abs() >= 0.02 || prog >= 0.98 {
                    s.blend_last_color_p = prog;
                    s.cur_scheme.clone().zip(s.next_scheme.clone())
                } else {
                    None
                };
                let img = if s.blend_frames.is_empty() {
                    None
                } else {
                    let idx = ((prog.clamp(0.0, 1.0) * (s.blend_frames.len() - 1) as f32).round() as usize)
                        .min(s.blend_frames.len() - 1);
                    if s.blend_last_idx == Some(idx) {
                        None
                    } else {
                        s.blend_last_idx = Some(idx);
                        if let Some(im) = &s.blend_images[idx] {
                            Some(im.clone())
                        } else {
                            let (ref mut buf, sz) = s.blend_frames[idx];
                            if buf.is_empty() {
                                None
                            } else {
                                let im = Image::from_rgba8(SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(buf, sz, sz));
                                *buf = Vec::new();
                                s.blend_images[idx] = Some(im.clone());
                                Some(im)
                            }
                        }
                    }
                };
                (img, schemes)
            });
            if let Some((sa, sb)) = schemes {
                set_scheme_lerp(ui, &sa, &sb, prog);
            }
            if let Some(img) = img {
                a.set_blend_frame(img);
            }
        }
        Evt::Switched(_) => {
            let final_sc = st(|s| {
                s.blend_frames.clear();
                s.blend_images.clear();
                s.blend_last_idx = None;
                let sc = s.next_scheme.take();
                if let Some(ref c) = sc {
                    s.cur_scheme = Some(c.clone());
                }
                sc
            });
            if let Some(sc) = final_sc {
                set_scheme(ui, &sc);
            }
            let next_bd = a.get_blend_to_backdrop();
            if next_bd.size().width > 0 {
                a.set_backdrop(next_bd);
            }
            a.set_blend_to_backdrop(Image::default());
            a.set_blend_frame(Image::default());
            let next_info = st(|s| {
                s.blending = false;
                s.blend_prepped = false;
                s.scrobbled = false;
                s.listened = 0.0;
                s.last_p = 0.0;
                s.play_ts = unix();
                let popped = s.queued_next.take();
                if let Some((ref nt, _)) = popped {
                    if s.pos + 1 < s.queue.len() {
                        s.pos += 1;
                    } else if s.repeat == 1 && s.queue.len() > 1 {
                        s.pos = 0;
                    }
                    s.cur = Some(nt.clone());
                    s.cur_pos = 0.0;
                    s.cur_dur = nt.duration as f64;
                    s.shown_pos = 0.0;
                }
                popped
            });
            a.set_blending(false);
            a.set_transition_progress(0.0);
            if let Some((t, _)) = next_info {
                let cover = if t.is_local() {
                    t.cover.clone()
                } else {
                    art::hires(&t.cover, BIG)
                };
                st(|s| s.cover_url = cover.clone());
                a.set_has_track(true);
                a.set_cur_id(t.id.clone().into());
                a.set_cur_title(t.title.clone().into());
                a.set_cur_artist(t.artist_line().into());
                a.set_cur_album(
                    t.album
                        .as_ref()
                        .map(|x| x.1.clone())
                        .unwrap_or_default()
                        .into(),
                );
                a.set_cur_local(t.is_local());
                a.set_cur_liked(st(|s| s.liked.contains(&t.id)));
                a.set_cur_downloaded(st(|s| s.downloaded.contains(&t.id)));
                a.set_cur_cover(image(&cover, BIG, true));
                a.set_queue_index(st(|s| s.pos) as i32);
                a.set_position(0.0);
                a.set_pos_text("0:00".into());
                if t.duration > 0 {
                    a.set_duration(t.duration as f32);
                    a.set_dur_text(fmt_time(t.duration).into());
                }
                load_backdrop(&cover);
                if !t.is_local() {
                    ctx().lib.put(&t);
                }
                ctx().lib.add_history(&t);
                mpris_update();
                lfm_now_playing();
            }
        }
        Evt::Ended => {
            let (cut, title) = st(|s| {
                let local = s.cur.as_ref().map(|t| t.is_local()).unwrap_or(true);
                (
                    !local && s.cur_dur > 30.0 && s.cur_pos < s.cur_dur - 8.0,
                    s.cur.as_ref().map(|t| t.title.clone()).unwrap_or_default(),
                )
            });
            if cut && korimako::yt::ytdlp_bin().is_none() {
                toast(
                    "YouTube only gives the first minute without yt-dlp. Install it to hear full songs",
                );
            } else if cut {
                toast(format!("YouTube cut “{title}” short"));
                st(|s| s.fails += 1);
                if st(|s| s.fails) >= 3 {
                    stop_after_fails(ui);
                    return;
                }
            }
            advance(ui, true);
        }
        Evt::Failed(_) => {
            let (t, fails) = st(|s| {
                s.fails += 1;
                (s.cur.clone(), s.fails)
            });
            a.set_buffering(false);
            if let Some(t) = t {
                if !t.is_local() {
                    let id = t.id.clone();
                    let title = t.title.clone();
                    spawn(async move {
                        let why = match ctx().hub.stream(&id).await {
                            Ok(_) => "the stream stopped".to_string(),
                            Err(e) => short_err(&e),
                        };
                        later(move |_| toast(format!("Couldn't play “{title}”: {why}")));
                    });
                } else {
                    toast(format!("Couldn't play “{}”", t.title));
                }
            }
            if fails >= 3 {
                stop_after_fails(ui);
                return;
            }
            let w = ui.as_weak();
            slint::Timer::single_shot(Duration::from_millis(1200), move || {
                if let Some(ui) = w.upgrade() {
                    advance(&ui, true);
                }
            });
        }
    }
}

fn stop_after_fails(ui: &AppWindow) {
    st(|s| {
        s.playing = false;
        s.fails = 0;
    });
    let a = ui.global::<App>();
    a.set_playing(false);
    a.set_buffering(false);
    ctx().player.send(Cmd::Stop);
    mpris_update();
}

fn toggle_play(ui: &AppWindow) {
    let (has, loaded) = st(|s| (s.cur.is_some(), s.loaded));
    if !has {
        return;
    }
    let playing = st(|s| s.playing);
    if !loaded && !playing {
        start(ui);
        return;
    }
    ctx().player.send(Cmd::Pause(playing));
    st(|s| s.playing = !playing);
    ui.global::<App>().set_playing(!playing);
    mpris_update();
}

fn unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn unix_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[cfg(windows)]
fn copy_text(text: &str) -> bool {
    arboard::Clipboard::new()
        .and_then(|mut c| c.set_text(text))
        .is_ok()
}

#[cfg(unix)]
fn copy_text(text: &str) -> bool {
    use std::io::Write;
    for (cmd, args) in [
        ("wl-copy", &[][..]),
        ("xclip", &["-selection", "clipboard"][..]),
        ("xsel", &["-b", "-i"][..]),
    ] {
        let Ok(mut c) = std::process::Command::new(cmd)
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        else {
            continue;
        };
        if let Some(mut i) = c.stdin.take() {
            let _ = i.write_all(text.as_bytes());
        }
        std::thread::spawn(move || {
            let _ = c.wait();
        });
        return true;
    }
    false
}

fn open_url(url: &str) {
    #[cfg(unix)]
    let mut c = std::process::Command::new("xdg-open");
    #[cfg(windows)]
    let mut c = {
        use std::os::windows::process::CommandExt;
        let mut c = std::process::Command::new("rundll32");
        c.arg("url.dll,FileProtocolHandler")
            .creation_flags(0x0800_0000);
        c
    };
    if let Ok(mut c) = c
        .arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
    {
        std::thread::spawn(move || {
            let _ = c.wait();
        });
    }
}

fn scrobble_of(t: &Track, dur: f64, ts: i64) -> korimako::lastfm::Scrobble {
    korimako::lastfm::Scrobble {
        artist: t
            .artists
            .first()
            .map(|a| a.name.clone())
            .unwrap_or_else(|| t.artist_line()),
        track: korimako::lastfm::clean_title(&t.title),
        album: t.album.as_ref().map(|a| a.1.clone()).unwrap_or_default(),
        duration: dur.max(t.duration as f64) as u32,
        ts,
    }
}

fn presence_update() {
    let want = st(|s| {
        let tx = s.discord_tx.as_ref()?;
        let activity = match (&s.cur, s.playing) {
            (Some(t), true) => {
                let pos = s.cur_pos + s.pos_at.map(|a| a.elapsed().as_secs_f64()).unwrap_or(0.0);
                let start = unix_ms() - (pos * 1000.0) as i64;
                let start = start - start.rem_euclid(1000);
                let dur = s.cur_dur.max(t.duration as f64);
                Some(korimako::discord::Activity {
                    id: t.id.clone(),
                    title: korimako::lastfm::clean_title(&t.title),
                    artist: t.artist_line(),
                    album: t.album.as_ref().map(|a| a.1.clone()).unwrap_or_default(),
                    cover: if t.is_local() {
                        String::new()
                    } else {
                        s.cover_url.clone()
                    },
                    start_ms: start,
                    end_ms: if dur > 0.0 {
                        start + (dur * 1000.0) as i64
                    } else {
                        0
                    },
                })
            }
            _ => None,
        };
        Some((
            tx.clone(),
            korimako::discord::Want {
                enabled: s.discord,
                client_id: s.discord_id.clone(),
                activity,
            },
        ))
    });
    if let Some((tx, w)) = want {
        tx.send_if_modified(|cur| {
            let same = cur.enabled == w.enabled
                && cur.client_id == w.client_id
                && match (&cur.activity, &w.activity) {
                    (Some(a), Some(b)) => {
                        a.id == b.id
                            && a.end_ms == b.end_ms
                            && (a.start_ms - b.start_ms).abs() < 2000
                    }
                    (None, None) => true,
                    _ => false,
                };
            if !same {
                *cur = w;
            }
            !same
        });
    }
}

fn lfm_queue() -> Vec<korimako::lastfm::Scrobble> {
    ctx()
        .lib
        .setting("lastfm_queue")
        .and_then(|r| serde_json::from_str(&r).ok())
        .unwrap_or_default()
}

fn lfm_save_queue(q: &[korimako::lastfm::Scrobble]) {
    let keep = &q[q.len().saturating_sub(1000)..];
    ctx().lib.set_setting(
        "lastfm_queue",
        &serde_json::to_string(keep).unwrap_or_default(),
    );
}

fn lfm_signed_out() {
    st(|s| s.lfm = None);
    ctx().lib.set_setting("lastfm_session", "");
    with_ui(|ui| {
        let a = ui.global::<App>();
        a.set_lastfm_state(0);
        a.set_lastfm_name("".into());
    });
    toast("Last.fm signed you out. Connect again in Settings");
}

fn lfm_flush() {
    let Some((keys, sk)) = st(|s| {
        if s.lfm_flushing {
            return None;
        }
        Some((s.lfm_keys.clone()?, s.lfm.as_ref()?.key.clone()))
    }) else {
        return;
    };
    let batch: Vec<_> = lfm_queue().into_iter().take(50).collect();
    if batch.is_empty() {
        return;
    }
    st(|s| s.lfm_flushing = true);
    spawn(async move {
        let http = ctx().hub.net().http.clone();
        let r = korimako::lastfm::scrobble(&http, &keys, &sk, &batch).await;
        later(move |_| {
            st(|s| s.lfm_flushing = false);
            use korimako::lastfm::Fail;
            match r {
                Ok(()) | Err(Fail::Drop(_)) => {
                    let mut q = lfm_queue();
                    q.retain(|x| !batch.contains(x));
                    lfm_save_queue(&q);
                    if !q.is_empty() {
                        lfm_flush();
                    }
                }
                Err(Fail::Auth) => lfm_signed_out(),
                Err(Fail::Retry(_)) => {}
            }
        });
    });
}

fn lfm_now_playing() {
    let Some((keys, sk, sc)) = st(|s| {
        let t = s.cur.as_ref()?;
        Some((
            s.lfm_keys.clone()?,
            s.lfm.as_ref()?.key.clone(),
            scrobble_of(t, s.cur_dur, s.play_ts),
        ))
    }) else {
        return;
    };
    spawn(async move {
        let http = ctx().hub.net().http.clone();
        if let Err(korimako::lastfm::Fail::Auth) =
            korimako::lastfm::now_playing(&http, &keys, &sk, &sc).await
        {
            later(|_| lfm_signed_out());
        }
    });
}

fn lfm_progress(p: f64) {
    let ready = st(|s| {
        if s.playing && p > s.last_p && p - s.last_p < 3.0 {
            s.listened += p - s.last_p;
        }
        s.last_p = p;
        let t = s.cur.as_ref()?;
        let dur = s.cur_dur.max(t.duration as f64);
        if s.scrobbled || s.lfm.is_none() || !korimako::lastfm::should_scrobble(dur, s.listened) {
            return None;
        }
        s.scrobbled = true;
        Some(scrobble_of(t, dur, s.play_ts))
    });
    if let Some(sc) = ready {
        let mut q = lfm_queue();
        q.push(sc);
        lfm_save_queue(&q);
        lfm_flush();
    }
}

fn lfm_connect(ui: &AppWindow) {
    let Some(keys) = st(|s| s.lfm_keys.clone()) else {
        toast("This build of korimako has no Last.fm key");
        return;
    };
    let ticket = LFM_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    ui.global::<App>().set_lastfm_state(1);
    spawn(async move {
        let http = ctx().hub.net().http.clone();
        let token = match korimako::lastfm::token(&http, &keys).await {
            Ok(t) => t,
            Err(e) => {
                let msg = short_err(&e);
                later(move |ui| {
                    ui.global::<App>().set_lastfm_state(0);
                    toast(format!("Couldn't reach Last.fm: {msg}"));
                });
                return;
            }
        };
        let url = korimako::lastfm::auth_url(&keys, &token);
        later(move |ui| {
            if st_gen() == ticket {
                ui.global::<App>().set_lastfm_url(url.clone().into());
                open_url(&url);
            }
        });
        for _ in 0..100 {
            tokio::time::sleep(Duration::from_secs(3)).await;
            if st_gen() != ticket {
                return;
            }
            match korimako::lastfm::session(&http, &keys, &token).await {
                Ok(Some(sess)) => {
                    later(move |ui| {
                        if st_gen() != ticket {
                            return;
                        }
                        ctx().lib.set_setting(
                            "lastfm_session",
                            &serde_json::to_string(&sess).unwrap_or_default(),
                        );
                        let a = ui.global::<App>();
                        a.set_lastfm_state(2);
                        a.set_lastfm_name(sess.name.clone().into());
                        toast(format!("Scrobbling to Last.fm as {}", sess.name));
                        st(|s| s.lfm = Some(sess));
                        lfm_now_playing();
                        lfm_flush();
                    });
                    return;
                }
                Ok(None) => {}
                Err(_) => {}
            }
        }
        later(move |ui| {
            if st_gen() == ticket {
                ui.global::<App>().set_lastfm_state(0);
                toast("Last.fm connection timed out");
            }
        });
    });
}

fn st_gen() -> u64 {
    LFM_GEN.load(std::sync::atomic::Ordering::Relaxed)
}

static LFM_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn mpris_update() {
    presence_update();
    let (status, meta, has_next, has_prev) = st(|s| {
        let status = if s.cur.is_none() {
            "Stopped"
        } else if s.playing {
            "Playing"
        } else {
            "Paused"
        };
        let meta = s.cur.as_ref().map(|t| Meta {
            id: t.id.clone(),
            title: t.title.clone(),
            artists: t.artists.iter().map(|a| a.name.clone()).collect(),
            album: t.album.as_ref().map(|a| a.1.clone()).unwrap_or_default(),
            art: if t.is_local() {
                format!("file://{}", t.cover)
            } else {
                s.cover_url.clone()
            },
            length_us: (s.cur_dur.max(t.duration as f64) * 1e6) as i64,
        });
        (
            status.to_string(),
            meta,
            s.pos + 1 < s.queue.len(),
            s.pos > 0,
        )
    });
    spawn(async move {
        if let Some(m) = MPRIS.get() {
            m.update(&status, meta, has_next, has_prev).await;
        }
    });
}

fn on_ctl(ui: &AppWindow, c: Ctl) {
    match c {
        Ctl::Raise => {
            let _ = ui.show();
        }
        Ctl::Play => {
            if !st(|s| s.playing) {
                toggle_play(ui);
            }
        }
        Ctl::Pause => {
            if st(|s| s.playing) {
                toggle_play(ui);
            }
        }
        Ctl::Toggle => toggle_play(ui),
        Ctl::Next => advance(ui, false),
        Ctl::Prev => prev(ui),
        Ctl::Stop => {
            ctx().player.send(Cmd::Pause(true));
            st(|s| s.playing = false);
            ui.global::<App>().set_playing(false);
            mpris_update();
        }
        Ctl::Seek(off) => {
            let p = st(|s| s.cur_pos) + off as f64 / 1e6;
            seek_abs(p.max(0.0));
        }
        Ctl::SetPos(us) => seek_abs(us as f64 / 1e6),
        Ctl::Volume(v) => set_volume(ui, v.clamp(0.0, 1.0) as f32),
    }
}

fn seek_abs(p: f64) {
    ctx().player.send(Cmd::Seek(p));
    st(|s| {
        s.cur_pos = p;
        s.shown_pos = p;
        s.last_p = p;
        s.pos_at = None;
    });
    presence_update();
    with_ui(|ui| {
        let a = ui.global::<App>();
        a.set_position(p as f32);
        a.set_pos_text(fmt_time(p as u32).into());
    });
    let us = (p * 1e6) as i64;
    spawn(async move {
        if let Some(m) = MPRIS.get() {
            m.position(us, true).await;
        }
    });
}

fn set_volume(ui: &AppWindow, v: f32) {
    ui.global::<App>().set_volume(v);
    ctx().player.send(Cmd::Volume((v as f64 * 100.0).round()));
    ctx().lib.set_setting("volume", &format!("{v:.2}"));
    spawn(async move {
        if let Some(m) = MPRIS.get() {
            m.volume(v as f64).await;
        }
    });
}

fn clear_lyrics(ui: &AppWindow) {
    st(|s| {
        s.lyrics_for.clear();
        s.lyr = None;
        s.lyr_line = -1;
        s.lyr_word = -1;
    });
    LYR.with(|m| m.set_vec(Vec::new()));
    let a = ui.global::<App>();
    a.set_lyric_index(-1);
    a.set_lyrics_synced(false);
    a.set_lyrics_source("".into());
}

fn load_lyrics(ui: &AppWindow) {
    let Some(t) = st(|s| s.cur.clone()) else {
        return;
    };
    if st(|s| s.lyrics_for == t.id) {
        return;
    }
    st(|s| s.lyrics_for = t.id.clone());
    ui.global::<App>().set_lyrics_loading(true);
    let dur = st(|s| s.cur_dur);
    spawn(async move {
        if let Some((l, src)) = ctx().dl.cached_lyrics(&t.id) {
            later(move |ui| show_lyrics(ui, &t.id, Some(l), &src));
            return;
        }
        let http = ctx().hub.net().http.clone();
        let album = t.album.as_ref().map(|a| a.1.clone()).unwrap_or_default();
        let artist = t.artist_line();
        let mut found = korimako::lyrics::fetch(&http, &t.title, &artist, &album, dur)
            .await
            .ok()
            .flatten();
        let mut src = "Synced lyrics from LRCLIB";
        if found.is_none()
            && !t.is_local()
            && let Ok(Some(txt)) = ctx().hub.net().yt.lyrics(&t.id).await
        {
            found = Some(Lyrics::plain(&txt));
            src = "";
        }
        later(move |ui| show_lyrics(ui, &t.id, found, src));
    });
}

fn show_lyrics(ui: &AppWindow, id: &str, found: Option<Lyrics>, src: &str) {
    {
        {
            if st(|s| s.lyrics_for != id) {
                return;
            }
            let a = ui.global::<App>();
            a.set_lyrics_loading(false);
            let Some(l) = found else { return };
            let synced = l.synced;
            let rows: Vec<LyricLine> = l
                .lines
                .iter()
                .map(|ln| LyricLine {
                    text: styled(ui, ln, if synced { 2 } else { 3 }, -1, 0.0),
                    state: if synced { 2 } else { 3 },
                    t: ln.t as f32,
                })
                .collect();
            LYR.with(|m| m.set_vec(rows));
            a.set_lyrics_synced(synced);
            a.set_lyrics_source(src.into());
            st(|s| {
                s.lyr = Some(l);
                s.lyr_line = -1;
                s.lyr_word = -1;
            });
            let p = live_pos();
            lyric_update(ui, p);
        }
    }
}

fn hex(c: slint::Color, a: f32) -> String {
    format!(
        "#{:02x}{:02x}{:02x}{:02x}",
        c.red(),
        c.green(),
        c.blue(),
        (a.clamp(0.0, 1.0) * 255.0) as u8
    )
}

fn md_escape(w: &str, out: &mut String) {
    for ch in w.chars() {
        if ch.is_ascii_punctuation() {
            out.push('\\');
        }
        out.push(ch);
    }
}

fn mix(a: slint::Color, b: slint::Color, t: f32) -> slint::Color {
    let t = t.clamp(0.0, 1.0);
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t) as u8;
    slint::Color::from_argb_u8(
        f(a.alpha(), b.alpha()),
        f(a.red(), b.red()),
        f(a.green(), b.green()),
        f(a.blue(), b.blue()),
    )
}

fn styled(
    ui: &AppWindow,
    ln: &korimako::lyrics::Line,
    state: i32,
    word: i32,
    prog: f32,
) -> slint::StyledText {
    let th = ui.global::<Theme>();
    let on = th.get_on_surface();
    let pri = th.get_primary();
    let text: String = ln.words.iter().map(|w| w.text.as_str()).collect();
    let text = text.trim();
    if text.is_empty() {
        return slint::StyledText::from_plain_text("♪");
    }
    let mut md = String::from("**");
    if state != 1 {
        md_escape(text, &mut md);
    } else {
        let n = ln.words.len();
        for (i, w) in ln.words.iter().enumerate() {
            let mut body = w.text.as_str();
            if i == 0 {
                body = body.trim_start();
            }
            if i + 1 == n {
                body = body.trim_end();
            }
            if body.is_empty() {
                continue;
            }
            let c = if (i as i32) < word {
                hex(on, 1.0)
            } else if i as i32 == word {
                let dim = slint::Color::from_argb_u8(90, on.red(), on.green(), on.blue());
                let c = mix(dim, pri, (prog * 1.6).min(1.0));
                hex(c, c.alpha() as f32 / 255.0)
            } else {
                hex(on, 0.35)
            };
            let (lead, rest) = body.split_at(body.len() - body.trim_start().len());
            let core = rest.trim_end();
            let trail = &rest[core.len()..];
            md.push_str(lead);
            md.push_str("<font color=\"");
            md.push_str(&c);
            md.push_str("\">");
            md_escape(core, &mut md);
            md.push_str("</font>");
            md.push_str(trail);
        }
    }
    md.push_str("**");
    slint::StyledText::from_markdown(&md)
        .unwrap_or_else(|_| slint::StyledText::from_plain_text(text))
}

fn live_pos() -> f64 {
    st(|s| {
        let extra = match (s.playing && s.loaded, s.pos_at) {
            (true, Some(at)) => at.elapsed().as_secs_f64().min(0.6),
            _ => 0.0,
        };
        s.cur_pos + extra
    })
}

fn lyric_update(ui: &AppWindow, p: f64) {
    let Some((idx, word, prog, prev)) = st(|s| {
        let l = s.lyr.as_ref()?;
        if !l.synced {
            return None;
        }
        let idx = l.line_at(p + 0.15).map(|i| i as i32).unwrap_or(-1);
        let (word, prog) = if idx >= 0 {
            let ln = &l.lines[idx as usize];
            let w = ln
                .words
                .iter()
                .rposition(|w| w.t <= p + 0.05)
                .map(|w| w as i32)
                .unwrap_or(-1);
            let prog = if w >= 0 {
                let wd = &ln.words[w as usize];
                ((p - wd.t) / (wd.end - wd.t).max(0.08)) as f32
            } else {
                0.0
            };
            (w, prog)
        } else {
            (-1, 0.0)
        };
        let q = (prog.clamp(0.0, 1.0) * 8.0) as i32;
        if idx == s.lyr_line && word == s.lyr_word && q == s.lyr_q {
            return None;
        }
        let prev = s.lyr_line;
        s.lyr_line = idx;
        s.lyr_word = word;
        s.lyr_q = q;
        Some((idx, word, prog, prev))
    }) else {
        return;
    };
    let lines = st(|s| s.lyr.as_ref().map(|l| l.lines.clone())).unwrap_or_default();
    LYR.with(|m| {
        if prev != idx {
            for (i, line) in lines.iter().enumerate().take(m.row_count()) {
                let want = if (i as i32) < idx {
                    0
                } else if i as i32 == idx {
                    1
                } else {
                    2
                };
                if let Some(mut r) = m.row_data(i)
                    && (r.state != want || i as i32 == prev)
                {
                    r.state = want;
                    r.text = styled(ui, line, want, if want == 1 { word } else { -1 }, prog);
                    m.set_row_data(i, r);
                }
            }
        } else if idx >= 0
            && let Some(mut r) = m.row_data(idx as usize)
        {
            r.text = styled(ui, &lines[idx as usize], 1, word, prog);
            m.set_row_data(idx as usize, r);
        }
    });
    ui.global::<App>().set_lyric_index(idx);
}

fn load_backdrop(url: &str) {
    if url.is_empty() {
        return;
    }
    let url = url.to_string();
    spawn(async move {
        let http = ctx().hub.net().http.clone();
        let Some(px) = art::load(&http, &url, 128).await else {
            return;
        };
        let b = art::backdrop(&px);
        later(move |ui| {
            if st(|s| s.cover_url != url) {
                return;
            }
            let buf = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(&b.rgba, b.size, b.size);
            ui.global::<App>().set_backdrop(Image::from_rgba8(buf));
        });
    });
}

fn frame_sync(ui: &AppWindow) {
    let playing = st(|s| s.playing);
    let a = ui.global::<App>();
    let open = a.get_np_open();
    let use_viz = a.get_viz();
    if playing {
        if let Some(v) = ctx().viz.as_ref().filter(|_| use_viz) {
            v.start();
        } else if let Some(v) = &ctx().viz {
            v.stop();
        }
        let ms = if open { 16 } else { 33 };
        FRAME.with(|t| {
            if !t.running() || t.interval() != Duration::from_millis(ms) {
                st(|s| s.last_tick = None);
                t.start(
                    slint::TimerMode::Repeated,
                    Duration::from_millis(ms),
                    || with_ui(tick),
                );
            }
        });
    } else {
        FRAME.with(|t| t.stop());
        if let Some(v) = &ctx().viz {
            v.stop();
        }
        BARS.with(|m| {
            for i in 0..m.row_count() {
                m.set_row_data(i, 0.0);
            }
        });
        a.set_bass(0.0);
    }
}

fn tick(ui: &AppWindow) {
    let a = ui.global::<App>();
    let now = Instant::now();
    let clock = st(|s| {
        let dt = s
            .last_tick
            .map(|l| now.duration_since(l).as_secs_f64())
            .unwrap_or(0.0)
            .min(0.1);
        s.last_tick = Some(now);
        s.clock += dt;
        s.clock
    });
    a.set_clock(clock as f32);
    if let Some(v) = ctx().viz.as_ref().filter(|_| a.get_viz()) {
        let bars = v.bars.lock().unwrap().clone();
        BARS.with(|m| {
            for (i, b) in bars.iter().enumerate() {
                if m.row_data(i)
                    .map(|o| (o - b).abs() > 0.004)
                    .unwrap_or(false)
                {
                    m.set_row_data(i, *b);
                }
            }
        });
        let n = bars.len();
        let mid = n / 2;
        let bass: f32 = bars[mid.saturating_sub(3)..(mid + 3).min(n)]
            .iter()
            .sum::<f32>()
            / 6.0;
        let b = st(|s| {
            s.bass = s.bass * 0.55 + bass * 0.45;
            s.bass
        });
        a.set_bass(b);
    }
    if a.get_np_open() && a.get_np_tab() == 1 {
        lyric_update(ui, live_pos());
    }
}

fn source_track(source: &str, i: usize) -> Option<Track> {
    st(|s| {
        if let Some(v) = s.tracks.get(source)
            && (!s.cards.contains_key(source) || !v.is_empty())
        {
            if let Some(c) = s.cards.get(source).and_then(|c| c.get(i)) {
                return v.iter().find(|t| t.id == c.id).cloned();
            }
            return v.get(i).cloned();
        }
        let c = s.cards.get(source)?.get(i)?;
        if c.kind != Kind::Track {
            return None;
        }
        Some(Track {
            id: c.id.clone(),
            title: c.title.clone(),
            artists: vec![korimako::model::Artist {
                id: None,
                name: c.subtitle.clone(),
            }],
            album: None,
            duration: 0,
            cover: c.cover.clone(),
            path: None,
        })
    })
}

fn source_card(source: &str, i: usize) -> Option<Card> {
    st(|s| s.cards.get(source).and_then(|c| c.get(i)).cloned())
}

fn play_from(ui: &AppWindow, source: &str, i: usize) {
    if let Some(src) = source.strip_suffix("-shuffle") {
        let v = st(|s| s.tracks.get(src).cloned().unwrap_or_default());
        play_list(ui, v, 0, true);
        return;
    }
    if source == "queue" {
        st(|s| s.pos = i.min(s.queue.len().saturating_sub(1)));
        start(ui);
        return;
    }
    let v = st(|s| s.tracks.get(source).cloned().unwrap_or_default());
    if v.is_empty() {
        return;
    }
    if source.starts_with("search") {
        if let Some(t) = v.get(i).cloned() {
            play_list(ui, vec![t], 0, false);
        }
        return;
    }
    play_list(ui, v, i, false);
}

fn fetch_tracks(c: Card, then: impl FnOnce(&AppWindow, Vec<Track>) + Send + 'static) {
    if c.kind == Kind::Track {
        spawn(async move {
            let net = ctx().hub.net();
            let t = match net.yt.details(&c.id).await {
                Ok(t) => t,
                Err(_) => Track {
                    id: c.id.clone(),
                    title: c.title.clone(),
                    artists: vec![korimako::model::Artist {
                        id: None,
                        name: c.subtitle.clone(),
                    }],
                    album: None,
                    duration: 0,
                    cover: c.cover.clone(),
                    path: None,
                },
            };
            later(move |ui| then(ui, vec![t]));
        });
        return;
    }
    if let Some(m) = daily_mix(&c.id) {
        with_ui(|ui| then(ui, m.tracks));
        return;
    }
    let key = format!("{}:{}", c.kind.as_str(), c.id);
    if let Some(col) = st(|s| s.detail_cache.get(&key).cloned()) {
        with_ui(|ui| then(ui, col.tracks));
        return;
    }
    toast(format!("Loading “{}”", c.title));
    spawn(async move {
        let net = ctx().hub.net();
        let r = match c.kind {
            Kind::Album => net.yt.album(&c.id).await,
            Kind::Artist => net.yt.artist(&c.id).await,
            _ => net.yt.playlist(&c.id).await,
        };
        later(move |ui| match r {
            Ok(col) => {
                st(|s| s.detail_cache.insert(key, col.clone()));
                if col.tracks.is_empty() {
                    toast("Nothing to play here");
                } else {
                    then(ui, col.tracks);
                }
            }
            Err(e) => toast(format!("Couldn't load: {}", short_err(&e))),
        });
    });
}

fn play_card(ui: &AppWindow, source: &str, i: usize, shuffle: bool) {
    if source == "playlists" {
        let pid = st(|s| s.playlists.get(i).map(|p| p.id));
        if let Some(pid) = pid {
            let v = ctx().lib.playlist_tracks(pid);
            if v.is_empty() {
                toast("This playlist is empty");
            }
            play_list(ui, v, 0, shuffle);
        }
        return;
    }
    if let Some(t) = source_track(source, i)
        && source_card(source, i)
            .map(|c| c.kind == Kind::Track)
            .unwrap_or(true)
    {
        let all = st(|s| s.tracks.get(source).cloned().unwrap_or_default());
        if all.len() > 1 {
            let idx = all.iter().position(|x| x.id == t.id).unwrap_or(0);
            play_list(ui, all, idx, shuffle);
        } else {
            play_list(ui, vec![t], 0, shuffle);
        }
        return;
    }
    let Some(c) = source_card(source, i) else {
        return;
    };
    fetch_tracks(c, move |ui, v| play_list(ui, v, 0, shuffle));
}

fn open_card(ui: &AppWindow, source: &str, i: usize) {
    if source == "playlists" {
        let pid = st(|s| s.playlists.get(i).map(|p| p.id));
        if let Some(pid) = pid {
            open_detail(ui, "local-playlist", &pid.to_string(), true);
        }
        return;
    }
    let Some(c) = source_card(source, i) else {
        return;
    };
    match c.kind {
        Kind::Track => play_card(ui, source, i, false),
        _ if c.id.starts_with("mix:") => open_detail(ui, "mix", &c.id, true),
        k => open_detail(ui, k.as_str(), &c.id, true),
    }
}

fn toggle_like(ui: &AppWindow, t: &Track) {
    let on = !st(|s| s.liked.contains(&t.id));
    ctx().lib.set_liked(t, on);
    st(|s| {
        if on {
            s.liked.insert(t.id.clone());
        } else {
            s.liked.remove(&t.id);
        }
    });
    refresh_liked_flags(ui);
    if on && st(|s| s.auto_dl) && !t.is_local() {
        ctx().dl.enqueue(vec![t.clone()]);
        refresh_liked_flags(ui);
    }
    if ui.global::<App>().get_page() == 2 && ui.global::<App>().get_lib_tab() == 0 && !on {
        refresh_library(ui);
    }
    toast(if on {
        "Added to liked songs"
    } else {
        "Removed from liked songs"
    });
}

fn insert_tracks(ui: &AppWindow, v: Vec<Track>, next: bool) {
    if v.is_empty() {
        return;
    }
    let empty = st(|s| s.queue.is_empty() || s.cur.is_none());
    if empty {
        play_list(ui, v, 0, false);
        return;
    }
    let n = v.len();
    st(|s| {
        if next {
            let at = (s.pos + 1).min(s.queue.len());
            for (k, t) in v.into_iter().enumerate() {
                s.queue.insert(at + k, t);
            }
        } else {
            s.queue.extend(v);
        }
    });
    refresh_queue(ui);
    mpris_update();
    let what = if n == 1 {
        "1 song".to_string()
    } else {
        format!("{n} songs")
    };
    toast(if next {
        format!("Playing {what} next")
    } else {
        format!("Added {what} to the queue")
    });
}

fn automix_progress() {
    let prep_queue = st(|s| {
        let Some(t) = s.cur.clone() else {
            return None;
        };
        let dur = s.cur_dur.max(t.duration as f64);
        let p = s.last_p;
        if s.blend
            && dur > 35.0
            && (dur - p) <= 25.0
            && !s.blend_prepped
        {
            let next_t = if s.pos + 1 < s.queue.len() {
                s.queue.get(s.pos + 1).cloned()
            } else if s.repeat == 1 && s.queue.len() > 1 {
                s.queue.first().cloned()
            } else {
                None
            };
            if next_t.is_some() {
                s.blend_prepped = true;
            }
            next_t
        } else {
            None
        }
    });
    if let Some(next_t) = prep_queue {
        let automix = st(|s| s.blend && !s.classic_crossfade);
        st(|s| s.queued_next = Some((next_t.clone(), String::new())));
        spawn(async move {
            if !next_t.is_local() && online() {
                let _ = ctx().hub.stream(&next_t.id).await;
            }
            ctx().player.send(Cmd::QueueNext {
                id: next_t.id.clone(),
                source: stream_url(&next_t),
                automix,
                gapless: false,
            });
        });
    }
}

fn start_radio(ui: &AppWindow, t: Track) {
    toast(format!("Starting radio for “{}”", t.title));
    let _ = ui;
    spawn(async move {
        let r = ctx().hub.net().yt.radio(&t.id).await;
        later(move |ui| match r {
            Ok(v) => {
                let p = korimako::reco::Profile::build(&ctx().lib);
                let mut v = korimako::reco::rank_autoplay(&p, std::slice::from_ref(&t), v);
                v.insert(0, t.clone());
                st(|s| s.shuffle = false);
                ui.global::<App>().set_shuffle(false);
                play_list(ui, v, 0, false);
                st(|s| s.radio_for = t.id.clone());
            }
            Err(e) => toast(format!("Couldn't start radio: {}", short_err(&e))),
        });
    });
}

fn menu_prepare(ui: &AppWindow, source: &str, i: usize) {
    let a = ui.global::<App>();
    let detail_local = a.get_detail_kind() == "local-playlist";
    let target = if source == "detail-playlist" {
        a.get_detail_id().parse().ok().map(Target::Local)
    } else if source == "playlists" {
        st(|s| s.playlists.get(i).map(|p| Target::Local(p.id)))
    } else if let Some(c) = source_card(source, i).filter(|c| c.kind != Kind::Track) {
        Some(Target::Card(c))
    } else {
        source_track(source, i).map(Target::Track)
    };
    let (kind, title, liked) = match &target {
        Some(Target::Track(t)) => ("track", t.title.clone(), st(|s| s.liked.contains(&t.id))),
        Some(Target::Card(c)) => (
            if c.kind == Kind::Artist {
                "artist"
            } else {
                "card"
            },
            c.title.clone(),
            ctx().lib.is_saved(c.kind, &c.id),
        ),
        Some(Target::Local(pid)) => (
            "playlist",
            ctx().lib.playlist_name(*pid).unwrap_or_default(),
            false,
        ),
        None => ("none", String::new(), false),
    };
    a.set_menu_kind(kind.into());
    a.set_menu_title(title.into());
    a.set_menu_liked(liked);
    a.set_menu_downloaded(match &target {
        Some(Target::Track(t)) => {
            st(|s| s.downloaded.contains(&t.id)) || ctx().dl.is_pending(&t.id).is_some()
        }
        _ => false,
    });
    a.set_menu_in_playlist(source == "detail" && detail_local);
    a.set_menu_in_queue(source == "queue" && st(|s| s.pos) != i);
    st(|s| s.menu = target);
    if st(|s| s.playlists.is_empty()) {
        refresh_playlists(ui);
    }
}

fn menu_action(ui: &AppWindow, action: &str, arg: i32) {
    let a = ui.global::<App>();
    a.set_menu_open(false);
    let Some(target) = st(|s| s.menu.clone()) else {
        return;
    };
    let source = a.get_menu_source().to_string();
    let index = a.get_menu_index() as usize;
    match (action, target) {
        ("play" | "shuffle", Target::Card(c)) => fetch_tracks(c, {
            let sh = action == "shuffle";
            move |ui, v| play_list(ui, v, 0, sh)
        }),
        ("play" | "shuffle", Target::Local(pid)) => {
            let v = ctx().lib.playlist_tracks(pid);
            play_list(ui, v, 0, action == "shuffle");
        }
        ("next" | "queue", Target::Track(t)) => insert_tracks(ui, vec![t], action == "next"),
        ("next" | "queue", Target::Card(c)) => {
            let next = action == "next";
            fetch_tracks(c, move |ui, v| insert_tracks(ui, v, next));
        }
        ("next" | "queue", Target::Local(pid)) => {
            insert_tracks(ui, ctx().lib.playlist_tracks(pid), action == "next")
        }
        ("radio", Target::Track(t)) => start_radio(ui, t),
        ("radio", Target::Card(c)) => fetch_tracks(c, |ui, v| {
            if let Some(t) = v.into_iter().next() {
                start_radio(ui, t);
            }
        }),
        ("like", Target::Track(t)) => toggle_like(ui, &t),
        ("download", Target::Track(t)) => {
            if st(|s| s.downloaded.contains(&t.id)) || ctx().dl.is_pending(&t.id).is_some() {
                undownload(ui, std::slice::from_ref(&t.id));
                toast("Removed download");
            } else {
                download(ui, vec![t]);
            }
        }
        ("download", Target::Card(c)) => fetch_tracks(c, download),
        ("download", Target::Local(pid)) => download(ui, ctx().lib.playlist_tracks(pid)),
        ("addpl", Target::Track(t)) => {
            let pid = arg as i64;
            ctx().lib.add_to_playlist(pid, &t);
            toast(format!(
                "Added to {}",
                ctx().lib.playlist_name(pid).unwrap_or_default()
            ));
            refresh_playlists(ui);
        }
        ("newpl", Target::Track(t)) => {
            st(|s| s.dialog_track = Some(t));
            open_dialog(ui, "New playlist", "", "newpl-add", 0);
        }
        ("artist", Target::Track(t)) => match t.first_artist_id() {
            Some(id) => open_detail(ui, "artist", &id, true),
            None => toast("No artist page for this song"),
        },
        ("album", Target::Track(t)) => match t.album.as_ref() {
            Some((id, _)) if !id.is_empty() => open_detail(ui, "album", id, true),
            _ => toast("No album for this song"),
        },
        ("save", Target::Card(c)) => {
            let on = !ctx().lib.is_saved(c.kind, &c.id);
            ctx().lib.set_saved(&c, on);
            if a.get_detail_id() == c.id.as_str() {
                a.set_detail_saved(on);
            }
            toast(if on {
                "Saved to your library"
            } else {
                "Removed from your library"
            });
            if a.get_page() == 2 {
                refresh_library(ui);
            }
        }
        ("unplaylist", Target::Track(t)) => {
            if let Ok(pid) = a.get_detail_id().parse::<i64>() {
                ctx().lib.remove_from_playlist(pid, &t.id);
                open_detail(ui, "local-playlist", &pid.to_string(), false);
                refresh_playlists(ui);
            }
        }
        ("unqueue", Target::Track(_)) => {
            st(|s| {
                if index < s.queue.len() && index != s.pos {
                    s.queue.remove(index);
                    if index < s.pos {
                        s.pos -= 1;
                    }
                }
            });
            refresh_queue(ui);
        }
        ("rename", Target::Local(pid)) => {
            let name = ctx().lib.playlist_name(pid).unwrap_or_default();
            open_dialog(ui, "Rename playlist", &name, "rename", pid as i32);
        }
        ("delete", Target::Local(pid)) => {
            ctx().lib.delete_playlist(pid);
            toast("Playlist deleted");
            refresh_playlists(ui);
            if a.get_page() == 4
                && a.get_detail_kind() == "local-playlist"
                && a.get_detail_id() == pid.to_string().as_str()
            {
                back(ui);
                if a.get_page() == 4 {
                    navigate(ui, 2);
                }
            }
        }
        _ => {}
    }
    let _ = source;
}

fn open_dialog(ui: &AppWindow, title: &str, text: &str, action: &str, arg: i32) {
    let a = ui.global::<App>();
    a.set_dialog_title(title.into());
    a.set_dialog_text(text.into());
    a.set_dialog_action(action.into());
    a.set_dialog_arg(arg);
    a.set_dialog_open(true);
}

fn dialog_done(ui: &AppWindow, text: &str) {
    let a = ui.global::<App>();
    let name = text.trim();
    if name.is_empty() {
        return;
    }
    a.set_dialog_open(false);
    let lib = &ctx().lib;
    match a.get_dialog_action().as_str() {
        "newpl" => {
            lib.create_playlist(name);
            toast(format!("Created “{name}”"));
        }
        "newpl-add" => {
            let pid = lib.create_playlist(name);
            if let Some(t) = st(|s| s.dialog_track.take()) {
                lib.add_to_playlist(pid, &t);
            }
            toast(format!("Added to “{name}”"));
        }
        "rename" => {
            let pid = a.get_dialog_arg() as i64;
            lib.rename_playlist(pid, name);
            if a.get_page() == 4 && a.get_detail_id() == pid.to_string().as_str() {
                a.set_detail_title(name.into());
            }
        }
        _ => {}
    }
    refresh_playlists(ui);
}

fn do_search(ui: &AppWindow, q: &str) {
    let q = q.trim().to_string();
    if q.is_empty() {
        return;
    }
    let a = ui.global::<App>();
    if a.get_page() != 1 {
        navigate(ui, 1);
    }
    a.set_search_loading(true);
    a.set_search_done(false);
    a.set_search_filter(0);
    a.set_suggestions(ModelRc::default());
    let mut recent: Vec<String> = ctx()
        .lib
        .setting("recent")
        .and_then(|r| serde_json::from_str(&r).ok())
        .unwrap_or_default();
    recent.retain(|x| !x.eq_ignore_ascii_case(&q));
    recent.insert(0, q.clone());
    recent.truncate(8);
    ctx().lib.set_setting(
        "recent",
        &serde_json::to_string(&recent).unwrap_or_default(),
    );
    set_recent(ui, &recent);
    let generation = st(|s| {
        s.search_gen += 1;
        s.suggest_gen += 1;
        s.search_gen
    });
    spawn(async move {
        let r = ctx().hub.net().yt.search(&q).await;
        later(move |ui| {
            if st(|s| s.search_gen) != generation {
                return;
            }
            let a = ui.global::<App>();
            a.set_search_loading(false);
            match r {
                Ok(r) => {
                    a.set_search_top(cards_model(&r.top));
                    a.set_search_tracks(tracks_model(&r.tracks));
                    a.set_search_albums(cards_model(&r.albums));
                    a.set_search_artists(cards_model(&r.artists));
                    a.set_search_playlists(cards_model(&r.playlists));
                    let top_tracks: Vec<Track> = r
                        .top
                        .iter()
                        .filter(|c| c.kind == Kind::Track)
                        .filter_map(|c| r.tracks.iter().find(|t| t.id == c.id).cloned())
                        .collect();
                    st(|s| {
                        s.cards.insert("search-top".into(), r.top);
                        s.tracks.insert("search-top".into(), top_tracks);
                        s.tracks.insert("search-tracks".into(), r.tracks);
                        s.cards.insert("search-albums".into(), r.albums);
                        s.cards.insert("search-artists".into(), r.artists);
                        s.cards.insert("search-playlists".into(), r.playlists);
                    });
                    a.set_search_corrected(
                        r.corrected
                            .clone()
                            .filter(|c| !c.eq_ignore_ascii_case(&q))
                            .unwrap_or_default()
                            .into(),
                    );
                    a.set_search_done(true);
                }
                Err(e) => {
                    a.set_search_done(false);
                    toast(format!("Search failed: {}", short_err(&e)));
                }
            }
        });
    });
}

fn set_recent(ui: &AppWindow, recent: &[String]) {
    let v: Vec<SharedString> = recent.iter().map(|s| s.into()).collect();
    ui.global::<App>()
        .set_recent_searches(ModelRc::new(VecModel::from(v)));
}

fn suggest(q: &str) {
    let q = q.trim().to_string();
    let generation = st(|s| {
        s.suggest_gen += 1;
        s.suggest_gen
    });
    if q.is_empty() {
        with_ui(|ui| ui.global::<App>().set_suggestions(ModelRc::default()));
        return;
    }
    spawn(async move {
        tokio::time::sleep(Duration::from_millis(220)).await;
        let ok = {
            let (tx, rx) = tokio::sync::oneshot::channel();
            later(move |_| {
                let _ = tx.send(st(|s| s.suggest_gen) == generation);
            });
            rx.await.unwrap_or(false)
        };
        if !ok {
            return;
        }
        let v = ctx().hub.net().yt.suggest(&q).await;
        later(move |ui| {
            if st(|s| s.suggest_gen) != generation {
                return;
            }
            let v: Vec<SharedString> = v.into_iter().take(7).map(SharedString::from).collect();
            ui.global::<App>()
                .set_suggestions(ModelRc::new(VecModel::from(v)));
        });
    });
}

fn load_home(ui: &AppWindow) {
    let a = ui.global::<App>();
    a.set_home_loading(st(|s| s.home_yt.is_none()));
    a.set_home_error("".into());
    render_home(ui);
    spawn(async move {
        let r = if online() {
            match tokio::spawn(async { ctx().hub.net().yt.home().await }).await {
                Ok(r) => r,
                Err(_) => Err(anyhow::anyhow!("couldn't reach YouTube Music")),
            }
        } else {
            Err(anyhow::anyhow!("you're offline"))
        };
        let ok = r.is_ok();
        later(move |ui| {
            let a = ui.global::<App>();
            a.set_home_loading(false);
            match r {
                Ok(v) => {
                    a.set_offline(false);
                    st(|s| {
                        s.home_loaded = true;
                        s.home_yt = Some(v);
                    });
                }
                Err(e) => {
                    if !ctx().lib.downloads().is_empty() || !ctx().lib.local_tracks().is_empty() {
                        a.set_offline(true);
                    } else if st(|s| s.home_yt.is_none()) {
                        a.set_home_error(short_err(&e).into());
                    }
                }
            }
            render_home(ui);
        });
        if ok {
            refresh_foryou(false);
            refresh_fresh();
        }
    });
}

fn refresh_foryou(force: bool) {
    if st(|s| s.foryou_busy) {
        return;
    }
    st(|s| s.foryou_busy = true);
    spawn(async move {
        let lib = ctx().lib.clone();
        let dir = ctx().dir.clone();
        let cur = korimako::reco::load(&dir);
        let p = korimako::reco::Profile::build(&lib);
        let f = if force || korimako::reco::stale(&cur, &p) {
            let net = ctx().hub.net();
            Some(korimako::reco::build(&net.yt, &lib, &dir).await)
        } else {
            cur
        };
        later(move |ui| {
            st(|s| {
                s.foryou_busy = false;
                if f.is_some() {
                    s.foryou = f;
                }
            });
            render_home(ui);
        });
    });
}

fn refresh_fresh() {
    if st(|s| s.fresh_busy) || !korimako::fresh::stale(&st(|s| s.fresh.clone())) {
        return;
    }
    st(|s| s.fresh_busy = true);
    spawn(async move {
        let net = ctx().hub.net();
        let f = korimako::fresh::build(&net, &ctx().lib, &ctx().dir).await;
        later(move |ui| {
            st(|s| {
                s.fresh_busy = false;
                s.fresh = Some(f);
            });
            render_home(ui);
        });
    });
}

fn fresh_cards() -> Vec<Card> {
    st(|s| {
        s.fresh
            .as_ref()
            .map(|f| korimako::fresh::cards(f, &s.fresh_seen))
            .unwrap_or_default()
    })
}

fn mark_fresh_seen(id: &str) -> bool {
    let hit = st(|s| {
        s.fresh
            .as_ref()
            .map(|f| {
                f.releases
                    .iter()
                    .any(|r| r.yt.as_ref().map(|c| c.id == id).unwrap_or(false))
            })
            .unwrap_or(false)
            && s.fresh_seen.insert(id.to_string())
    });
    if hit {
        let v = st(|s| s.fresh_seen.clone());
        ctx()
            .lib
            .set_setting("fresh_seen", &serde_json::to_string(&v).unwrap_or_default());
    }
    hit
}

fn mix_cards() -> Vec<Card> {
    st(|s| {
        s.foryou
            .as_ref()
            .map(|f| {
                f.mixes
                    .iter()
                    .enumerate()
                    .map(|(i, m)| Card {
                        kind: Kind::Playlist,
                        id: format!("mix:{i}"),
                        title: m.title.clone(),
                        subtitle: m.subtitle.clone(),
                        cover: m.cover.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default()
    })
}

fn daily_mix(id: &str) -> Option<korimako::reco::Mix> {
    let i: usize = id.strip_prefix("mix:")?.parse().ok()?;
    st(|s| s.foryou.as_ref().and_then(|f| f.mixes.get(i).cloned()))
}

fn render_home(ui: &AppWindow) {
    let a = ui.global::<App>();
    let offline = a.get_offline();
    let lib = &ctx().lib;
    let mut shelves = Vec::new();
    let mut seen = HashSet::new();
    let recent: Vec<Track> = lib
        .history(40)
        .into_iter()
        .filter(|t| seen.insert(t.id.clone()) && (!offline || is_offline_ready(t)))
        .take(20)
        .collect();
    if !recent.is_empty() {
        shelves.push(Shelf {
            title: "Jump back in".into(),
            cards: vec![],
            tracks: recent,
        });
    }
    if offline {
        let dls = lib.downloads();
        if !dls.is_empty() {
            shelves.push(Shelf {
                title: "Downloaded".into(),
                cards: vec![],
                tracks: dls,
            });
        }
        let local = lib.local_tracks();
        if !local.is_empty() {
            shelves.push(Shelf {
                title: "On this computer".into(),
                cards: vec![],
                tracks: local.into_iter().take(30).collect(),
            });
        }
    } else {
        let mixes = mix_cards();
        if !mixes.is_empty() {
            shelves.push(Shelf {
                title: "Your daily mixes".into(),
                cards: mixes,
                tracks: vec![],
            });
        }
        let fresh = fresh_cards();
        if !fresh.is_empty() {
            shelves.push(Shelf {
                title: "New from artists you love".into(),
                cards: fresh,
                tracks: vec![],
            });
        }
        let discover = st(|s| {
            s.foryou
                .as_ref()
                .map(|f| f.discover.clone())
                .unwrap_or_default()
        });
        if discover.len() >= 6 {
            shelves.push(Shelf {
                title: "Recommended for you".into(),
                cards: vec![],
                tracks: discover,
            });
        }
        let hist = lib.most_played(20);
        if hist.len() >= 6 {
            shelves.push(Shelf {
                title: "On repeat".into(),
                cards: vec![],
                tracks: hist,
            });
        }
        let p = korimako::reco::Profile::build(lib);
        let old = korimako::reco::forgotten(&p, lib);
        if old.len() >= 6 {
            shelves.push(Shelf {
                title: "Forgotten favorites".into(),
                cards: vec![],
                tracks: old,
            });
        }
        if let Some(v) = st(|s| s.home_yt.clone()) {
            shelves.extend(v);
        }
    }
    a.set_home_shelves(shelves_model("home", &shelves));
}

fn set_warp_ui(state: i32, status: &str, ip: &str) {
    let (status, ip) = (status.to_string(), ip.to_string());
    with_ui(|ui| {
        let a = ui.global::<App>();
        a.set_warp_state(state);
        a.set_warp_status(status.into());
        a.set_warp_ip(ip.into());
    });
}

fn connect(enabled: bool) {
    if !enabled {
        let dir = ctx().dir.clone();
        match Net::new(&dir, None) {
            Ok(n) => ctx().hub.set(n),
            Err(e) => toast(format!("Network error: {e}")),
        }
        set_warp_ui(0, "Off. YouTube sees your own address.", "");
        after_connect();
        return;
    }
    if !online() {
        set_warp_ui(
            3,
            "You're offline. korimako will connect when the internet is back.",
            "",
        );
        with_ui(load_home);
        spawn(async move {
            while !online() {
                tokio::time::sleep(Duration::from_secs(10)).await;
            }
            later(move |ui| {
                st(|s| s.home_loaded = false);
                let a = ui.global::<App>();
                a.set_offline(false);
                connect(a.get_warp_enabled());
            });
        });
        return;
    }
    set_warp_ui(1, "Connecting to Cloudflare…", "");
    spawn(async move {
        let dir = ctx().dir.clone();
        let socks = match WARP_SOCKS.get() {
            Some(s) => Ok(*s),
            None => match tokio::time::timeout(Duration::from_secs(30), warp::start(&dir)).await {
                Ok(Ok(w)) => {
                    let _ = WARP_SOCKS.set(w.socks);
                    Ok(w.socks)
                }
                Ok(Err(e)) => Err(short_err(&e)),
                Err(_) => Err("timed out".to_string()),
            },
        };
        match socks {
            Ok(s) => {
                match Net::new(&dir, Some(s)) {
                    Ok(n) => ctx().hub.set(n),
                    Err(e) => {
                        later(move |_| set_warp_ui(3, &format!("Couldn't start: {e}"), ""));
                        return;
                    }
                }
                later(|_| {
                    set_warp_ui(2, "Connected. YouTube only sees a Cloudflare address.", "");
                    after_connect();
                });
                if let Ok((ip, on)) = warp::trace(s).await {
                    later(move |ui| {
                        if ui.global::<App>().get_warp_enabled() {
                            set_warp_ui(
                                2,
                                if on {
                                    "Connected. YouTube only sees a Cloudflare address."
                                } else {
                                    "Connected, but Cloudflare doesn't report WARP."
                                },
                                &ip,
                            );
                        }
                    });
                }
            }
            Err(e) => {
                if let Ok(n) = Net::new(&dir, None) {
                    ctx().hub.set(n);
                }
                later(move |_| {
                    set_warp_ui(
                        3,
                        &format!("Couldn't connect ({e}). Using your own connection."),
                        "",
                    );
                    after_connect();
                });
            }
        }
    });
}

fn online() -> bool {
    ["1.1.1.1:53", "[2606:4700:4700::1111]:53"].iter().any(|a| {
        let bind = if a.starts_with('[') {
            "[::]:0"
        } else {
            "0.0.0.0:0"
        };
        std::net::UdpSocket::bind(bind)
            .and_then(|u| u.connect(a))
            .is_ok()
    })
}

fn after_connect() {
    lfm_flush();
    with_ui(|ui| {
        if !st(|s| s.home_loaded) {
            load_home(ui);
        }
    });
}

fn expand(p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/")
        && let Some(h) = dirs::home_dir()
    {
        return h.join(rest);
    }
    if p == "~" {
        return dirs::home_dir().unwrap_or_default();
    }
    PathBuf::from(p)
}

fn wire(ui: &AppWindow) {
    let a = ui.global::<App>();
    let w = ui.as_weak();
    macro_rules! on {
        ($setter:ident, |$ui:ident $(, $arg:ident : $t:ty)*| $body:block) => {{
            let w = w.clone();
            a.$setter(move |$($arg: $t),*| {
                if let Some(u) = w.upgrade() {
                    let $ui = &u;
                    $body
                }
            });
        }};
    }
    on!(on_navigate, |ui, p: i32| { navigate(ui, p) });
    on!(on_back, |ui| { back(ui) });
    on!(on_open_card, |ui, s: SharedString, i: i32| {
        open_card(ui, &s, i as usize)
    });
    on!(on_play_card, |ui, s: SharedString, i: i32| {
        play_card(ui, &s, i as usize, false)
    });
    on!(on_open_artist, |ui, id: SharedString| {
        open_detail(ui, "artist", &id, true)
    });
    on!(on_open_remote, |ui, id: SharedString| {
        open_detail(ui, "playlist", &id, true)
    });
    on!(on_open_genre, |ui, id: SharedString| {
        open_detail(ui, "genre", &id, true)
    });
    on!(on_open_charts, |ui, id: SharedString| {
        let replace =
            ui.global::<App>().get_page() == 4 && ui.global::<App>().get_detail_kind() == "charts";
        open_detail(ui, "charts", &id, !replace)
    });
    on!(on_open_link, |_ui, u: SharedString| { open_url(&u) });
    on!(on_copy_link, |_ui, u: SharedString| {
        toast(if copy_text(&u) {
            "Link copied, paste it in your browser"
        } else {
            "Couldn't copy the link"
        });
    });
    on!(on_play_from, |ui, s: SharedString, i: i32| {
        play_from(ui, &s, i as usize)
    });
    on!(on_play_detail, |ui, shuffle: bool| {
        let v = st(|s| s.tracks.get("detail").cloned().unwrap_or_default());
        play_list(ui, v, 0, shuffle);
    });
    on!(on_toggle_save, |ui| {
        if let Some(c) = detail_card() {
            let on = !ctx().lib.is_saved(c.kind, &c.id);
            ctx().lib.set_saved(&c, on);
            ui.global::<App>().set_detail_saved(on);
            toast(if on {
                "Saved to your library"
            } else {
                "Removed from your library"
            });
        }
    });
    on!(on_start_radio_detail, |ui| {
        if let Some(t) = st(|s| s.tracks.get("detail").and_then(|v| v.first().cloned())) {
            start_radio(ui, t);
        }
    });
    on!(on_like, |ui, s: SharedString, i: i32| {
        if let Some(t) = source_track(&s, i as usize) {
            toggle_like(ui, &t);
        }
    });
    on!(on_like_current, |ui| {
        if let Some(t) = st(|s| s.cur.clone()) {
            toggle_like(ui, &t);
        }
    });
    on!(on_search, |ui, q: SharedString| { do_search(ui, &q) });
    on!(on_search_edited, |_ui, q: SharedString| { suggest(&q) });
    on!(on_toggle_play, |ui| { toggle_play(ui) });
    on!(on_next, |ui| { advance(ui, false) });
    on!(on_prev, |ui| { prev(ui) });
    on!(on_seek, |_ui, v: f32| {
        let d = st(|s| s.cur_dur);
        if d > 0.0 {
            seek_abs(v as f64 * d);
        }
    });
    on!(on_set_volume, |ui, v: f32| { set_volume(ui, v) });
    on!(on_toggle_shuffle, |ui| {
        let on = !st(|s| s.shuffle);
        st(|s| {
            s.shuffle = on;
            if on {
                s.original = Some(s.queue.clone());
                let at = s.pos + 1;
                if at < s.queue.len() {
                    let mut rest = s.queue.split_off(at);
                    let n = rest.len();
                    for k in (1..n).rev() {
                        s.seed ^= s.seed << 13;
                        s.seed ^= s.seed >> 7;
                        s.seed ^= s.seed << 17;
                        let j = (s.seed % (k as u64 + 1)) as usize;
                        rest.swap(k, j);
                    }
                    s.queue.extend(rest);
                }
            } else if let Some(orig) = s.original.take() {
                let cur = s.cur.as_ref().map(|t| t.id.clone());
                let extra: Vec<Track> = s
                    .queue
                    .iter()
                    .filter(|t| !orig.iter().any(|o| o.id == t.id))
                    .cloned()
                    .collect();
                s.queue = orig;
                s.queue.extend(extra);
                if let Some(c) = cur
                    && let Some(p) = s.queue.iter().position(|t| t.id == c)
                {
                    s.pos = p;
                }
            }
        });
        if st(|s| s.seed == 0) {
            rand(1);
        }
        ui.global::<App>().set_shuffle(on);
        refresh_queue(ui);
        mpris_update();
    });
    on!(on_cycle_repeat, |ui| {
        let r = st(|s| {
            s.repeat = (s.repeat + 1) % 3;
            s.repeat
        });
        ui.global::<App>().set_repeat(r);
        mpris_update();
    });
    on!(on_play_queue, |ui, i: i32| {
        play_from(ui, "queue", i as usize)
    });
    on!(on_open_now_playing, |ui, open: bool| {
        let a = ui.global::<App>();
        if open && !a.get_has_track() {
            return;
        }
        a.set_np_open(open);
        frame_sync(ui);
        if open && a.get_np_tab() == 1 {
            load_lyrics(ui);
        }
    });
    on!(on_np_tab_changed, |ui, t: i32| {
        ui.global::<App>().set_np_tab(t);
        if t == 1 {
            st(|s| s.lyr_line = -2);
            load_lyrics(ui);
            lyric_update(ui, live_pos());
        }
    });
    on!(on_seek_to, |_ui, t: f32| {
        if t >= 0.0 {
            seek_abs(t as f64);
        }
    });
    on!(on_set_viz, |ui, on: bool| {
        let a = ui.global::<App>();
        if on && ctx().viz.is_none() {
            toast("Install cava to turn on the visualizer");
            return;
        }
        a.set_viz(on);
        ctx().lib.set_setting("viz", if on { "1" } else { "0" });
        if !on {
            BARS.with(|m| (0..m.row_count()).for_each(|i| m.set_row_data(i, 0.0)));
            a.set_bass(0.0);
        }
        frame_sync(ui);
    });
    on!(on_set_glass, |ui, on: bool| {
        ui.global::<App>().set_glass(on);
        ctx().lib.set_setting("glass", if on { "1" } else { "0" });
        st(|s| s.glass = on);
    });
    on!(on_menu_prepare, |ui, s: SharedString, i: i32| {
        menu_prepare(ui, &s, i as usize)
    });
    on!(on_menu_action, |ui, s: SharedString, arg: i32| {
        menu_action(ui, &s, arg)
    });
    on!(on_open_playlist, |ui, id: i32| {
        open_detail(ui, "local-playlist", &id.to_string(), true)
    });
    on!(on_new_playlist, |ui| {
        open_dialog(ui, "New playlist", "", "newpl", 0)
    });
    on!(on_dialog_done, |ui, t: SharedString| {
        dialog_done(ui, &t)
    });
    on!(on_lib_tab_changed, |ui, t: i32| {
        ui.global::<App>().set_lib_tab(t);
        refresh_library(ui);
    });
    on!(on_scan_local, |ui, p: SharedString| {
        let p = p.trim().to_string();
        if p.is_empty() {
            return;
        }
        let path = expand(&p);
        if !path.is_dir() {
            toast("That folder doesn't exist");
            return;
        }
        ctx().lib.set_setting("local_dir", &p);
        let a = ui.global::<App>();
        a.set_local_dir(p.into());
        a.set_scanning(true);
        spawn(async move {
            let lib = ctx().lib.clone();
            let n = tokio::task::spawn_blocking(move || lib.scan(&path))
                .await
                .unwrap_or(0);
            later(move |ui| {
                ui.global::<App>().set_scanning(false);
                refresh_library(ui);
                toast(format!(
                    "Found {n} {}",
                    if n == 1 { "song" } else { "songs" }
                ));
            });
        });
    });
    on!(on_set_warp, |ui, on: bool| {
        ui.global::<App>().set_warp_enabled(on);
        ctx().lib.set_setting("warp", if on { "1" } else { "0" });
        connect(on);
    });
    on!(on_set_dynamic, |ui, on: bool| {
        ui.global::<App>().set_dynamic_color(on);
        ctx().lib.set_setting("dynamic", if on { "1" } else { "0" });
        st(|s| s.dynamic = on);
        if on {
            let url = st(|s| s.cover_url.clone());
            if !url.is_empty() {
                request_theme(&url, BIG);
            }
        } else {
            default_scheme(ui);
        }
    });
    on!(on_set_autoplay, |ui, on: bool| {
        ui.global::<App>().set_autoplay(on);
        ctx()
            .lib
            .set_setting("autoplay", if on { "1" } else { "0" });
        st(|s| s.autoplay = on);
        if on {
            maybe_autoplay(ui);
        }
    });
    on!(on_set_blend, |ui, on: bool| {
        ui.global::<App>().set_blend(on);
        ctx()
            .lib
            .set_setting("blend", if on { "1" } else { "0" });
        st(|s| {
            s.blend = on;
            if !on {
                s.blend_prepped = false;
                s.queued_next = None;
            }
        });
        if !on {
            ctx().player.send(Cmd::ClearNext);
            ui.global::<App>().set_transition_kind("".into());
        }
    });
    on!(on_set_classic_crossfade, |ui, on: bool| {
        ui.global::<App>().set_classic_crossfade(on);
        ctx()
            .lib
            .set_setting("classic_crossfade", if on { "1" } else { "0" });
        st(|s| s.classic_crossfade = on);
    });
    on!(on_lastfm_connect, |ui| {
        lfm_connect(ui);
    });
    on!(on_lastfm_disconnect, |ui| {
        LFM_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let was = st(|s| s.lfm.take()).is_some();
        ctx().lib.set_setting("lastfm_session", "");
        let a = ui.global::<App>();
        a.set_lastfm_state(0);
        a.set_lastfm_name("".into());
        if was {
            toast("Disconnected from Last.fm");
        }
    });
    on!(on_set_discord, |ui, on: bool| {
        ui.global::<App>().set_discord_on(on);
        ctx().lib.set_setting("discord", if on { "1" } else { "0" });
        st(|s| s.discord = on);
        presence_update();
    });
    on!(on_clear_history, |ui| {
        ctx().lib.clear_history();
        refresh_library(ui);
        toast("History cleared");
    });
    on!(on_reset_warp, |_ui| {
        warp::forget(&ctx().dir);
        toast("A new WARP identity will be used next time korimako starts");
    });
    on!(on_retry_home, |ui| { load_home(ui) });
    on!(on_download_detail, |ui| {
        let v = st(|s| s.tracks.get("detail").cloned().unwrap_or_default());
        let all = !v.is_empty()
            && st(|s| {
                v.iter()
                    .all(|t| s.downloaded.contains(&t.id) || t.is_local())
            });
        if all {
            let ids: Vec<String> = v.iter().map(|t| t.id.clone()).collect();
            undownload(ui, &ids);
            toast("Removed downloads");
        } else {
            download(ui, v);
        }
        detail_dl_flag(ui);
    });
    on!(on_download_current, |ui| {
        let Some(t) = st(|s| s.cur.clone()) else {
            return;
        };
        if st(|s| s.downloaded.contains(&t.id)) || ctx().dl.is_pending(&t.id).is_some() {
            undownload(ui, std::slice::from_ref(&t.id));
            toast("Removed download");
        } else {
            download(ui, vec![t]);
        }
    });
    on!(on_set_auto_dl, |ui, on: bool| {
        ui.global::<App>().set_auto_dl(on);
        ctx().lib.set_setting("auto_dl", if on { "1" } else { "0" });
        st(|s| s.auto_dl = on);
        if on {
            download(ui, ctx().lib.liked());
        }
    });
    on!(on_clear_downloads, |ui| {
        ctx().dl.cancel_all();
        let ids: Vec<String> = st(|s| s.downloaded.iter().cloned().collect());
        undownload(ui, &ids);
        toast("All downloads removed");
    });
    on!(on_cancel_downloads, |ui| {
        ctx().dl.cancel_all();
        refresh_liked_flags(ui);
        toast("Downloads cancelled");
    });
    on!(on_goto_current_artist, |ui| {
        if let Some(id) = st(|s| s.cur.as_ref().and_then(|t| t.first_artist_id())) {
            open_detail(ui, "artist", &id, true);
        }
    });
    on!(on_goto_current_album, |ui| {
        if let Some((id, _)) = st(|s| s.cur.as_ref().and_then(|t| t.album.clone())) {
            open_detail(ui, "album", &id, true);
        }
    });
}

fn main() -> anyhow::Result<()> {
    let dir = dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("korimako");
    std::fs::create_dir_all(&dir)?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .thread_name("korimako-io")
        .build()?;
    let lib = Arc::new(Library::open(&dir)?);
    let hub = Hub::new(dir.clone(), Net::new(&dir, None)?);
    let proxy = rt.block_on(proxy::serve(hub.clone()))?;

    let imgs = Arc::new(ImgQ::default());
    imgs.workers(&rt, 10);
    let ui = AppWindow::new()?;
    let _ = slint::set_xdg_app_id("korimako");
    UI.with(|u| *u.borrow_mut() = Some(ui.as_weak()));
    let _ = WEAK.set(SendWeak(ui.as_weak()));

    let volume: f32 = lib
        .setting("volume")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.8);
    let pw = ui.as_weak();
    let player = Player::spawn(dir.join("automix-cache"), volume as f64 * 100.0, move |e| {
        let _ = pw.upgrade_in_event_loop(move |ui| on_evt(&ui, e));
    })?;

    let viz = Viz::new(&dir);
    let has_viz = viz.is_some();
    art::set_cache(
        dirs::cache_dir()
            .unwrap_or_else(|| dir.clone())
            .join("korimako")
            .join("art"),
    );
    rt.spawn_blocking(|| art::prune_cache(300 << 20));
    let dl = korimako::dl::Downloads::new(&dir, lib.clone(), hub.clone(), proxy, on_dl);
    dl.start(rt.handle(), 2);
    let _ = CTX.set(Ctx {
        rt: rt.handle().clone(),
        hub,
        lib: lib.clone(),
        player,
        proxy,
        dir,
        imgs,
        viz,
        dl,
    });

    let a = ui.global::<App>();
    let warp_on = lib.setting("warp").map(|v| v == "1").unwrap_or(true);
    let dynamic = lib.setting("dynamic").map(|v| v == "1").unwrap_or(true);
    let autoplay = lib.setting("autoplay").map(|v| v == "1").unwrap_or(true);
    let blend = lib.setting("blend").map(|v| v == "1").unwrap_or(true);
    let classic_cf = lib
        .setting("classic_crossfade")
        .map(|v| v == "1")
        .unwrap_or(false);
    st(|s| {
        s.liked = lib.liked_set();
        s.downloaded = lib.downloaded_set();
        s.auto_dl = lib.setting("auto_dl").map(|v| v == "1").unwrap_or(false);
        s.dynamic = dynamic;
        s.autoplay = autoplay;
        s.blend = blend;
        s.classic_crossfade = classic_cf;
        s.foryou = korimako::reco::load(&ctx().dir);
        s.fresh = korimako::fresh::load(&ctx().dir);
        s.fresh_seen = ctx()
            .lib
            .setting("fresh_seen")
            .and_then(|r| serde_json::from_str(&r).ok())
            .unwrap_or_default();
        s.here = Some(Nav::Page(0));
    });
    a.set_version(VERSION.into());
    a.set_greeting(greeting().into());
    a.set_volume(volume);
    a.set_warp_enabled(warp_on);
    a.set_dynamic_color(dynamic);
    a.set_autoplay(autoplay);
    a.set_blend(blend);
    a.set_classic_crossfade(classic_cf);
    a.set_auto_dl(st(|s| s.auto_dl));
    a.set_glass(lib.setting("glass").map(|v| v == "1").unwrap_or(true));
    a.set_viz_available(has_viz);
    a.set_viz_supported(cfg!(unix));
    a.set_viz(has_viz && lib.setting("viz").map(|v| v == "1").unwrap_or(true));
    BARS.with(|m| a.set_bars(ModelRc::from(m.clone())));
    LYR.with(|m| a.set_lyric_lines(ModelRc::from(m.clone())));
    a.set_ytdlp(korimako::yt::ytdlp_bin().is_some());
    rt.spawn(async {
        let r = korimako::tools::ensure().await;
        let found = korimako::yt::ytdlp_bin().is_some();
        let note = match r {
            Err(e) if !found => format!("Couldn't set up yt-dlp ({e}). Install yt-dlp with your package manager and restart korimako."),
            _ => String::new(),
        };
        later(move |ui| {
            let a = ui.global::<App>();
            a.set_ytdlp(found);
            if !note.is_empty() {
                a.set_ytdlp_note(note.into());
            }
        });
    });
    a.set_local_dir(
        lib.setting("local_dir")
            .unwrap_or_else(|| "~/Music".into())
            .into(),
    );
    let recent: Vec<String> = lib
        .setting("recent")
        .and_then(|r| serde_json::from_str(&r).ok())
        .unwrap_or_default();
    set_recent(&ui, &recent);
    default_scheme(&ui);
    wire(&ui);
    importer::setup(&ui);
    refresh_playlists(&ui);
    dl_status(&ui);

    rt.spawn(async move {
        let Ok((m, mut rx)) = Mpris::start().await else {
            return;
        };
        let _ = MPRIS.set(m);
        while let Some(c) = rx.recv().await {
            let w = ctx_weak();
            let _ = w.upgrade_in_event_loop(move |ui| on_ctl(&ui, c));
        }
    });

    let lfm_keys = lib
        .setting("lastfm_api")
        .and_then(|k| korimako::lastfm::Keys::parse(&k))
        .or_else(korimako::lastfm::Keys::builtin);
    let lfm: Option<korimako::lastfm::Session> = lib
        .setting("lastfm_session")
        .and_then(|r| serde_json::from_str(&r).ok());
    let discord_id = lib
        .setting("discord_id")
        .filter(|i| korimako::discord::valid_id(i))
        .or_else(korimako::discord::builtin_id)
        .unwrap_or_default();
    let discord_on =
        !discord_id.is_empty() && lib.setting("discord").map(|v| v == "1").unwrap_or(false);
    a.set_lastfm_ready(lfm_keys.is_some());
    a.set_lastfm_state(if lfm.is_some() { 2 } else { 0 });
    a.set_lastfm_name(
        lfm.as_ref()
            .map(|l| l.name.clone())
            .unwrap_or_default()
            .into(),
    );
    a.set_discord_ready(!discord_id.is_empty());
    a.set_discord_on(discord_on);
    let tx = korimako::discord::spawn(rt.handle(), |state| {
        let v = match state {
            korimako::discord::State::Off => 0,
            korimako::discord::State::NoDiscord => 1,
            korimako::discord::State::Connected => 2,
            korimako::discord::State::BadId => 3,
        };
        later(move |ui| ui.global::<App>().set_discord_state(v));
    });
    st(|s| {
        s.lfm_keys = lfm_keys;
        s.lfm = lfm;
        s.discord = discord_on;
        s.discord_id = discord_id;
        s.discord_tx = Some(tx);
    });
    presence_update();

    connect(warp_on);
    korimako::update::cleanup();
    a.set_update_supported(korimako::update::kind().is_some());
    a.on_check_update(|| update_check(true));
    a.on_apply_update(|| {
        if let Some(v) = &ctx().viz {
            v.stop();
        }
        ctx().player.send(Cmd::Stop);
        if let Err(e) = korimako::update::restart() {
            toast(format!(
                "Couldn't restart ({e}). Close and reopen korimako to update"
            ));
        }
    });
    if korimako::update::kind().is_some() {
        slint::Timer::single_shot(Duration::from_secs(20), || update_check(false));
        let t = slint::Timer::default();
        t.start(
            slint::TimerMode::Repeated,
            Duration::from_secs(6 * 3600),
            || update_check(false),
        );
        std::mem::forget(t);
    }
    #[cfg(feature = "demo")]
    if let Ok(script) = std::env::var("KORIMAKO_DEMO") {
        let out = PathBuf::from(std::env::var("KORIMAKO_SHOTS").unwrap_or_else(|_| ".".into()));
        demo::run(&ui, script, out);
    }
    ui.run()?;
    if let Some(v) = &ctx().viz {
        v.stop();
    }
    ctx().player.send(Cmd::Stop);
    rt.shutdown_timeout(Duration::from_millis(300));
    Ok(())
}
